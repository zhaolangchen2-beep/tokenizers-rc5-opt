"""Compare fresh-request Python ID output paths with the existing RC5 wheel."""

from array import array
import gc
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from capture204 import DEPLOY, params


def worker():
    import numpy as np
    sys.path.insert(0, str(DEPLOY / "inputs"))
    from bench_rc5 import load_inputs, ordered_stream
    from tokenizers import Tokenizer

    model, rows, expected = load_inputs(DEPLOY / "inputs")
    tokenizer = Tokenizer.from_file(str(model)).compile()
    modes = {
        "ids": lambda encoding: encoding.ids,
        "ids_numpy": lambda encoding: np.asarray(encoding.ids, dtype=np.int64),
        "dlpack_numpy": lambda encoding: np.from_dlpack(encoding.ids_dlpack),
        "dlpack_list": lambda encoding: np.from_dlpack(encoding.ids_dlpack).tolist(),
    }
    for row in rows:
        encoding = tokenizer.encode(row["prompt"], add_special_tokens=False)
        reference = np.frombuffer(expected[row["id"]], dtype=np.uint32)
        if array("I", encoding.ids).tobytes() != expected[row["id"]]:
            raise ValueError(f"List mismatch: {row['id']}")
        direct = modes["dlpack_numpy"](encoding)
        if direct.dtype != np.int64 or not np.array_equal(direct, reference):
            raise ValueError(f"Tensor output mismatch: {row['id']}")
        converted = modes["dlpack_list"](encoding)
        if not isinstance(converted, list) or any(type(value) is not int for value in converted):
            raise ValueError(f"Unexpected list type: {row['id']}")
        if array("I", converted).tobytes() != expected[row["id"]]:
            raise ValueError(f"Converted list mismatch: {row['id']}")
    gc.collect()
    gc.disable()
    measurements = []
    order = tuple(modes)
    for block in range(2 * len(order)):
        shift = block % len(order)
        for mode in order[shift:] + order[:shift]:
            for row in ordered_stream(rows, block):
                start = perf_counter_ns()
                encoding = tokenizer.encode(row["prompt"], add_special_tokens=False)
                encoded = perf_counter_ns()
                ids = modes[mode](encoding)
                length = len(ids)
                end = perf_counter_ns()
                if length != 524288:
                    raise ValueError(f"Unexpected length: {row['id']}")
                measurements.append({
                    "block": block, "mode": mode, "request": row["id"],
                    "encode_ns": encoded - start, "output_ns": end - encoded, "total_ns": end - start,
                })
                del ids, encoding
    print(json.dumps({
        "numpy": np.__version__, "affinity": sorted(os.sched_getaffinity(0)),
        "references_validated": len(rows), "measurements": measurements,
    }))


def run():
    sys.path.insert(0, str(DEPLOY))
    import verify204 as guard

    output = Path(sys.argv[1])
    baseline = guard.protected()
    guard.ensure_window()
    env = dict(params("candidate", 8), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    numpy = find_spec("numpy")
    if numpy is None or numpy.origin is None:
        raise RuntimeError("No existing NumPy installation was found")
    env["PYTHONPATH"] += os.pathsep + str(Path(numpy.origin).parent.parent)
    stdout, stderr = guard.guarded(
        [sys.executable, str(Path(__file__).resolve()), "--worker"], guard.CPUS,
        env, baseline,
    )
    with output.open("x") as stream:
        stream.write(stdout)
    if stderr:
        print(stderr, file=sys.stderr)
    result = json.loads(stdout)
    print(
        f"Validated {result['references_validated']} 512K outputs and collected "
        f"{len(result['measurements'])} timed requests."
    )


if __name__ == "__main__":
    worker() if sys.argv[1] == "--worker" else run()
