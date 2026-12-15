"""Collect a task-clock profile of the established 512K Qwen prompt workload."""

import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()

    assert os.sched_getaffinity(0) == {args.cpu}
    assert args.blocks > 0
    cases = args.work / "four_classics/inference_prompts"
    sys.path.insert(0, str(cases))
    from bench_prompts import ELFS, WARM, digest, load, ordered_stream, pack
    from tokenizers import Tokenizer

    mode = "9654-avx512"
    history = json.loads((args.work / "historical-x86-summary.json").read_text())
    ELFS[mode] = history["binary_sha"]
    model = args.work / "model/tokenizer.json"
    first_tokenizer, rows, prompt_sha, elf_sha = load(cases / "prompts-512k.jsonl", model, mode)
    assert prompt_sha == history["prompt_sha"]
    assert len(rows) == 5 and all(row["workload"] == "zh-doc-512k" for row in rows)
    refs_path = cases / "refs-512k.ids.gz"
    ref_info = json.loads(refs_path.with_suffix(".json").read_text())
    refs = refs_path.read_bytes()
    assert ref_info["prompt_sha"] == prompt_sha and digest(refs) == ref_info["refs_sha"]
    payload = memoryview(gzip.decompress(refs))
    expected = {}
    offset = 0
    for row in rows:
        length = ref_info["lengths"][row["id"]]
        assert length == 524288
        end = offset + 4 * length
        expected[row["id"]] = payload[offset:end]
        offset = end
    assert offset == len(payload) and len(expected) == len(ref_info["lengths"])

    clock = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    n_checks = 0
    windows_path = args.out / "windows.jsonl"
    with (
        (args.out / "perf.ctl").open("w", buffering=1) as control,
        (args.out / "perf.ack").open("r", buffering=1) as ack,
        windows_path.open("x", buffering=1) as windows,
    ):
        def command(action):
            control.write(action + "\n")
            response = ack.readline().strip("\0\r\n ")
            if response != "ack":
                raise RuntimeError(f"perf did not acknowledge {action!r}: {response!r}")

        for block in range(args.blocks):
            tokenizer = first_tokenizer if block == 0 else Tokenizer.from_file(str(model))
            for _ in range(8):
                tokenizer.encode(WARM, add_special_tokens=False).ids
            gc.collect()
            for request in ordered_stream(rows, block):
                command("enable")
                start = clock()
                try:
                    encoding = tokenizer.encode(request["prompt"], add_special_tokens=False)
                    encode_end = clock()
                    ids = encoding.ids
                    output_end = clock()
                finally:
                    command("disable")
                assert pack(ids) == expected[request["id"]], (block, request["id"], len(ids))
                windows.write(json.dumps({
                    "block": block, "request": request["id"], "tokens": len(ids),
                    "pid": os.getpid(), "start_ns": start,
                    "encode_end_ns": encode_end, "output_end_ns": output_end,
                }) + "\n")
                n_checks += 1
                del ids, encoding
            del tokenizer
            if block == 0:
                del first_tokenizer

    metadata = {
        "blocks": args.blocks, "validated_requests": n_checks, "cpu": args.cpu,
        "python": sys.version.split()[0], "prompt_sha": prompt_sha,
        "refs_sha": ref_info["refs_sha"], "binary_sha": elf_sha,
        "fused_pretoken": os.environ.get("HF_FUSED_AVX512"),
        "nfc_fast_path": os.environ.get("HF_NFC_AVX512"),
        "clock": "CLOCK_MONOTONIC", "phase_windows_file": windows_path.name,
    }
    (args.out / "capture.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
