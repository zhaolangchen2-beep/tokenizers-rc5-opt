"""Encode the five 512K inputs under the instrumented RC5 screen build."""
import argparse
from array import array
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--support", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.support))
    from bench_rc5 import load_inputs
    from tokenizers import Tokenizer

    model, rows, reference = load_inputs(args.work)
    tok = Tokenizer.from_file(str(model)).compile()
    for row in rows[:2]:
        tok.encode(row["prompt"], add_special_tokens=False)
    for row in rows:
        print("SCREEN_BEGIN", row["id"], file=sys.stderr, flush=True)
        encoding = tok.encode(row["prompt"], add_special_tokens=False)
        if array("I", encoding.ids).tobytes() != reference[row["id"]]:
            raise ValueError(f"Unexpected tokens for {row['id']}")
        print("SCREEN_END", file=sys.stderr, flush=True)
    print(json.dumps({"requests": len(rows), "ids_match": True}))


if __name__ == "__main__":
    main()
