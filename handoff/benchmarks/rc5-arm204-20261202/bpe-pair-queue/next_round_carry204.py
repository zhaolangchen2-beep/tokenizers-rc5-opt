"""Guarded A/B for short ASCII inputs that exercise multipass."""

from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import resource
import sys
from time import perf_counter_ns, process_time_ns

from bench_pair_queue import BASELINE, DEPLOY, ROOT


def worker(case, block):
    sys.path.insert(0, str(DEPLOY / "inputs"))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers

    model, _, _ = load_inputs(DEPLOY / "inputs")
    if not Path(tokenizers.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise RuntimeError("The extension did not load from the designated overlay")
    start = perf_counter_ns()
    tokenizer = Tokenizer.from_file(str(model)).compile()
    compile_ns = perf_counter_ns() - start
    rng = random.Random(164329 + block)
    prompts = []
    for length in (7, 11, 17, 23):
        for _ in range(32):
            words = ["".join(rng.choices("aeiostnrcldpmg", k=length)) for _ in range(24)]
            prompts.append(" ".join(words))
    rng.shuffle(prompts)
    for text in prompts[:8]:
        tokenizer.encode(text, add_special_tokens=False)
    digest = sha256()
    measurements = []
    for index, text in enumerate(prompts):
        cpu_start = process_time_ns()
        start = perf_counter_ns()
        output = tokenizer.encode(text, add_special_tokens=False)
        duration = perf_counter_ns() - start
        cpu = process_time_ns() - cpu_start
        ids = array("I", output.ids)
        digest.update(len(ids).to_bytes(4, "little"))
        digest.update(ids)
        measurements.append({"block": block, "request": index, "wall_ns": duration, "cpu_ns": cpu})
    print(json.dumps({
        "case": case, "measurements": measurements, "id_digest": digest.hexdigest(),
        "compile_ns": compile_ns, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }))


def collect(rounds, control="baseline", candidate="carry", stem="next-carry-ascii"):
    sys.path.insert(0, str(DEPLOY))
    import verify204 as guard

    before = guard.protected()
    guard.ensure_window()
    path = ROOT / f"{stem}.jsonl"
    start = len(path.read_text().splitlines()) if path.exists() else 0
    with path.open("a") as output:
        for block in range(start, rounds):
            cases = (control, candidate) if block % 2 == 0 else (candidate, control)
            results = []
            for case in cases:
                overlay = BASELINE if case == "baseline" else ROOT / "overlay" / case
                env = dict(os.environ, PYTHONPATH=str(overlay), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                           HF_PAR_BPE="0", HF_FUSED_SIMD="1", HF_NFC_SIMD="1")
                stdout, _ = guard.guarded([sys.executable, str(Path(__file__)), "worker", case, str(block)],
                                          guard.CPUS[:1], env, before)
                results.append(json.loads(stdout))
            if results[0]["id_digest"] != results[1]["id_digest"]:
                raise RuntimeError("Generated ASCII token ID mismatch")
            print(json.dumps(results), file=output, flush=True)
            print(f"ASCII carry {block + 1}/{rounds}", flush=True)
    if guard.protected() != before:
        raise RuntimeError("Protected container state changed")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        collect(int(sys.argv[1]), *sys.argv[2:])
