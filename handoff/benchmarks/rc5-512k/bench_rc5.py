"""Measure the official HF Tokenizers RC5 wheel on the pinned 512K prompts."""

import argparse
from array import array
from collections import defaultdict, deque
import gc
import gzip
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
from statistics import median, quantiles
import sys
from time import perf_counter_ns


VERSION = "1.0.0rc5"
RELEASE_COMMIT = "1915b16c31697df364a757bfddb6841012e8f4eb"
MODEL_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
PROMPT_SHA = "093e667ac1c62ae4a2074b77338f80154aafdd89bebb276690fd6b515ce8f940"
REFS_SHA = "46813975dcbe2cc361f902e9da927e30952cfc20892a6faa57053d128b3a25ca"
WARM = "<|im_start|>user\nVexing zebrafish; 安卡拉。𝄞<|im_end|>\n<|im_start|>assistant\n"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_inputs(work):
    cases = work / "four_classics/inference_prompts"
    model = work / "model/tokenizer.json"
    prompts = cases / "prompts-512k.jsonl"
    refs = cases / "refs-512k.ids.gz"
    for path, expected in ((model, MODEL_SHA), (prompts, PROMPT_SHA), (refs, REFS_SHA)):
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
    rows = [json.loads(line) for line in prompts.read_text(encoding="utf-8").splitlines()]
    lengths = json.loads(refs.with_suffix(".json").read_text())["lengths"]
    payload = memoryview(gzip.decompress(refs.read_bytes()))
    if len(rows) != 5 or len({row["id"] for row in rows}) != 5 or len({row["prompt"] for row in rows}) != 5:
        raise ValueError("expected five distinct requests")
    expected = {}
    offset = 0
    for row in rows:
        if row["workload"] != "zh-doc-512k" or lengths[row["id"]] != 524288:
            raise ValueError(f"unexpected request: {row['id']}")
        end = offset + 4 * lengths[row["id"]]
        expected[row["id"]] = payload[offset:end]
        offset = end
    if offset != len(payload) or expected.keys() != lengths.keys():
        raise ValueError("reference ID manifest does not match requests")
    return model, rows, expected


def ordered_stream(rows, block):
    sessions = defaultdict(deque)
    for row in rows:
        sessions[row["session"]].append(row)
    picker = random.Random(90121 + block)
    while sessions:
        keys = list(sessions)
        picker.shuffle(keys)
        for key in keys:
            yield sessions[key].popleft()
            if not sessions[key]:
                del sessions[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=10)
    args = parser.parse_args()
    if args.blocks < 1 or os.sched_getaffinity(0) != {args.cpu}:
        parser.error("use a positive block count and taskset to select the requested CPU")
    if version("tokenizers") != VERSION or sys.byteorder != "little" or array("I").itemsize != 4:
        raise RuntimeError("expected RC5 and little-endian 32-bit ID storage")
    from tokenizers import Tokenizer, tokenizers

    model, rows, expected = load_inputs(args.work)
    raw = []
    observed_workers = 0
    with args.output.open("x", encoding="utf-8") as output:
        for block in range(args.blocks):
            compiled = Tokenizer.from_file(str(model)).compile()
            for _ in range(8):
                compiled.encode(WARM, add_special_tokens=False).ids
            gc.collect()
            results = []
            for row in ordered_stream(rows, block):
                start = perf_counter_ns()
                encoding = compiled.encode(row["prompt"], add_special_tokens=False)
                split = perf_counter_ns()
                ids = encoding.ids
                end = perf_counter_ns()
                if array("I", ids).tobytes() != expected[row["id"]]:
                    raise ValueError(f"token IDs differ for block {block}, request {row['id']}")
                results.append({
                    "request": row["id"], "tokens": len(ids), "encode_ns": split - start,
                    "ids_ns": end - split, "total_ns": end - start,
                })
                del ids, encoding
            del compiled
            output.write(json.dumps({"block": block, "results": results}) + "\n")
            raw.append(results)
            observed_workers = max(observed_workers, sum(
                task.read_text().startswith("tk-encode-")
                for task in Path("/proc/self/task").glob("*/comm")
            ))

    summary = {
        "version": VERSION, "release_commit": RELEASE_COMMIT, "cpu": args.cpu,
        "python": sys.version.split()[0], "binary_sha256": sha256(Path(tokenizers.__file__)),
        "model_sha256": MODEL_SHA, "prompt_sha256": PROMPT_SHA, "refs_sha256": REFS_SHA,
        "blocks": args.blocks, "full_id_checks": sum(len(block) for block in raw),
        "output": "Encoding.ids", "affinity": sorted(os.sched_getaffinity(0)),
        "observed_tokenizer_worker_threads": observed_workers,
        "raw_sha256": sha256(args.output),
        "p50_ms": {
            phase: median(median(row[f"{phase}_ns"] for row in block) for block in raw) / 1e6
            for phase in ("encode", "ids", "total")
        },
        "request_p95_ms": quantiles([row["total_ns"] for block in raw for row in block],
                                     n=100, method="inclusive")[94] / 1e6,
    }
    with args.output.with_suffix(".summary.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
