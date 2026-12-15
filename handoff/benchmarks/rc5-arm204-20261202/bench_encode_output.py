"""Compare equivalent encoder outputs across the two RC5 wheels on 950-204."""

from array import array
import gc
from hashlib import file_digest
from importlib.util import find_spec
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns


DEPLOY = Path("/tmp/tok-rc5-sve2.Uci20nvR")
WHEELS = {
    "old": ("9839d0fa", DEPLOY / "overlay" / "candidate", "5c595d84f78fbeb5467408fd381ead439ef2069df9ef9577cb2d747d16f5eb57"),
    "new": ("1619e7af", DEPLOY / "encode-output-s8FX8NjH" / "overlay", "1c3662e30b0ff7acf4e2f2b04b73882c93d144a4d9fe7a0dd56391a5b65cde49"),
}


def worker(variant, pair, scope):
    import numpy as np
    sys.path.insert(0, str(DEPLOY / "inputs"))
    from bench_rc5 import load_inputs, ordered_stream
    from tokenizers import Encoding, Tokenizer, tokenizers

    model, rows, expected = load_inputs(DEPLOY / "inputs")
    compiled = Tokenizer.from_file(str(model)).compile()
    commit, overlay, expected_hash = WHEELS[variant]
    library = Path(tokenizers.__file__)
    with library.open("rb") as stream:
        actual_hash = file_digest(stream, "sha256").hexdigest()
    if actual_hash != expected_hash or not library.is_relative_to(overlay):
        raise RuntimeError("The loaded extension does not match the benchmark wheel")

    def encoding(text):
        return compiled.encode(text, add_special_tokens=False)

    def legacy_list(text):
        return encoding(text).ids

    def legacy_numpy(text):
        return np.from_dlpack(encoding(text).ids_dlpack)

    modes = {
        "encoding": encoding,
        "legacy_list": legacy_list,
        "legacy_numpy": legacy_numpy,
        "output_list": legacy_list,
        "output_numpy": legacy_numpy,
    }
    if variant == "new":
        modes["output_list"] = lambda text: compiled.encode(text, add_special_tokens=False, output="list")
        modes["output_numpy"] = lambda text: compiled.encode(text, add_special_tokens=False, output="numpy")
    if scope == "encoding":
        modes = {"encoding": encoding}

    for row in rows:
        ref = expected[row["id"]]
        for mode, encode in modes.items():
            result = encode(row["prompt"])
            if mode == "encoding":
                if not isinstance(result, Encoding):
                    raise TypeError(type(result))
                result = result.ids
            if mode.endswith("numpy"):
                same = (
                    isinstance(result, np.ndarray) and result.dtype == np.int64
                    and result.shape == (524288,)
                    and np.array_equal(result, np.frombuffer(ref, dtype=np.uint32))
                )
            else:
                same = isinstance(result, list) and array("I", result).tobytes() == ref
            if not same:
                raise RuntimeError(f"Incorrect {mode} output for {row['id']}")
    del result
    gc.collect()
    gc.disable()

    measurements = []
    blocks = 6 if scope == "encoding" else 2
    for block in range(blocks * pair, blocks * (pair + 1)):
        order = list(modes)
        random.Random(365932 + block).shuffle(order)
        for mode in order:
            encode = modes[mode]
            for row in ordered_stream(rows, block):
                text = row["prompt"]
                start = perf_counter_ns()
                result = encode(text)
                end = perf_counter_ns()
                measurements.append({"block": block, "mode": mode, "request": row["id"], "ns": end - start})
                del result
    print(json.dumps({
        "variant": variant, "commit": commit, "elf_sha256": actual_hash, "numpy": np.__version__,
        "affinity": sorted(os.sched_getaffinity(0)), "full_id_checks": len(rows) * len(modes),
        "measurements": measurements,
    }))


def collect(output, pairs, scope):
    sys.path.insert(0, str(DEPLOY))
    import verify204 as guard

    numpy = find_spec("numpy")
    if numpy is None or numpy.origin is None:
        raise RuntimeError("NumPy is required for the array comparison")
    numpy_dir = Path(numpy.origin).parent.parent
    baseline = guard.protected()
    guard.ensure_window()
    complete = len(output.read_text().splitlines()) if output.exists() else 0
    with output.open("a") as stream:
        for pair in range(complete, pairs):
            trial = {}
            for variant in ("old", "new") if pair % 2 == 0 else ("new", "old"):
                _, overlay, _ = WHEELS[variant]
                env = dict(
                    os.environ,
                    PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                    PYTHONPATH=os.pathsep.join(map(str, (overlay, numpy_dir))),
                    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                    HF_PAR_BPE="1", HF_FUSED_SIMD="1", HF_NFC_SIMD="1",
                    HF_PAR_BPE_TRACE="0", HF_FUSED_TRACE="0", HF_NFC_TRACE="0",
                )
                stdout, _ = guard.guarded(
                    [sys.executable, str(Path(__file__).resolve()), "worker", variant, str(pair), scope],
                    guard.CPUS, env, baseline,
                )
                trial[variant] = json.loads(stdout)
            print(json.dumps({"pair": pair, **trial}), file=stream, flush=True)
            print(f"Completed pair {pair + 1}/{pairs}", flush=True)
    if guard.protected() != baseline:
        raise RuntimeError("Protected container state changed")


if __name__ == "__main__":
    scope = sys.argv[-1] if sys.argv[-1] == "encoding" else "all"
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]), scope)
    else:
        collect(Path(sys.argv[1]), int(sys.argv[2]), scope)
