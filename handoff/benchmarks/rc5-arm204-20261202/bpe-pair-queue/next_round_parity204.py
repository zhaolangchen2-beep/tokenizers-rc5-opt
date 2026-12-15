"""Check all exposed encoding fields on full requests and generated short cases."""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

from bench_pair_queue import BASELINE, DEPLOY, ROOT


def short_inputs():
    rng = random.Random(726155)
    alphabets = ("aaabbccdd", "0123456789abcdef", "秋风山川日月云星雨", "aéα한 🙂-_\n")
    for size in (0, 1, 2, 7, 8, 9, 23, 24, 25, 40, 64, 256):
        for alphabet in alphabets:
            yield "".join(rng.choice(alphabet) for _ in range(size))
            yield " " + "".join(rng.choice(alphabet) for _ in range(size))
    for pattern in ("a", "ab", "aaab", "山", "🍃", "abc123"):
        for count in range(2, 25):
            yield pattern * count


def worker():
    sys.path.insert(0, str(DEPLOY / "inputs"))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer, tokenizers

    library = Path(tokenizers.__file__).resolve()
    if not library.is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise RuntimeError("The extension did not load from the designated overlay")
    model, rows, expected = load_inputs(DEPLOY / "inputs")
    tokenizer = Tokenizer.from_file(str(model)).compile()

    def fingerprint(text, reference=None):
        encoding = tokenizer.encode(text, add_special_tokens=False)
        ids = array("I", encoding.ids).tobytes()
        if reference is not None and ids != reference:
            raise RuntimeError("Full-length ID mismatch")
        types = array("I", encoding.type_ids).tobytes()
        attention = array("I", encoding.attention_mask).tobytes()
        return sha256(len(ids).to_bytes(8, "little") + ids + types + attention).hexdigest()

    results = {
        "full": [fingerprint(row["prompt"], expected[row["id"]]) for row in rows],
        "generated": [fingerprint(text) for text in short_inputs()],
    }
    print(json.dumps(results))


def verify(cases, prefix):
    sys.path.insert(0, str(DEPLOY))
    import verify204 as guard

    before = guard.protected()
    guard.ensure_window()
    report = ROOT / f"{prefix}.json"
    output = json.loads(report.read_text()) if report.exists() else {}
    reference = None
    for case in ("baseline", *cases):
        overlay = BASELINE if case == "baseline" else ROOT / "overlay" / case
        env = dict(os.environ, PYTHONPATH=str(overlay), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   HF_PAR_BPE="0", HF_FUSED_SIMD="1", HF_NFC_SIMD="1")
        path = ROOT / f"{prefix}-{case}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            stdout, _ = guard.guarded([sys.executable, str(Path(__file__)), "worker"], guard.CPUS[:1], env, before)
            result = json.loads(stdout)
        if reference is None:
            reference = result
        elif result != reference:
            raise RuntimeError(f"Encoding mismatch for {case}")
        path.write_text(json.dumps(result))
        output[case] = {group: len(checks) for group, checks in result.items()}
        report.write_text(json.dumps(output, indent=2))
        print(case, output[case], flush=True)
    if guard.protected() != before:
        raise RuntimeError("Protected container state changed")


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        parser = ArgumentParser()
        parser.add_argument("--prefix", default="next-parity")
        parser.add_argument("cases", nargs="+")
        args = parser.parse_args()
        verify(args.cases, args.prefix)
