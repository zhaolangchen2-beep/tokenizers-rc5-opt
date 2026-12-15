"""Summarize perf task-clock samples for the pinned HF RC3 AVX-512 build."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import re
from statistics import median


ELF_SHA = "7f73fd34e7aae67f5647bf5aa046a036222baa7115c8712c0f45334b23af537a"
HEADER = re.compile(r"^\s*\S.*?\s+(\d+)/(\d+)\s+(\d+)\.(\d{9}):\s+(\d+)\s+task-clock:\s*$")
FRAME = re.compile(r"^\s+[0-9a-f]+\s+(.+?)\s+\((.+)\)$")
OFFSET = re.compile(r"^(.*)\+0x([0-9a-f]+)$")
STAGES = (
    ("special", "特殊及追加 token 匹配"),
    ("nfc", "NFC 归一化"),
    ("pretoken", "预分词与边界生成"),
    ("word_cache", "词片哈希及动态缓存读写"),
    ("static_vocab", "静态词表快捷查找"),
    ("bpe_merge", "BPE 合并"),
    ("native_write", "原生 ID 写入、缓冲区与后处理"),
    ("native_other", "其他原生开销及未细分样本"),
    ("python_ids", "Python .ids 列表输出"),
)

# Offsets in PipelineTokenizer::encode_sequence_with for ELF_SHA.
# The release binary inlines tokenize_spans; these ranges were checked against
# the emitted instructions and the cache / fold / emit order in bpe/model.rs.
PIPELINE_RANGES = {
    "word_cache": (
        (0x4ED, 0x731), (0x833, 0x896), (0x8A7, 0x9A0),
        (0xAFA, 0xD13), (0xD55, 0xDFC),
    ),
    "static_vocab": ((0x731, 0x7B6),),
    "bpe_merge": ((0x7B6, 0x7E3),),
    "native_write": (
        (0x44B, 0x470), (0x7E3, 0x833), (0x896, 0x8A7),
        (0x9A0, 0x9DC), (0x9FF, 0xAFA), (0xDFC, 0xF2A), (0xF40, 0xF70),
    ),
}


def load_symbols(directory):
    result = {}
    left = (directory / "tokenizer-symbols.txt").read_text(encoding="utf-8").splitlines()
    right = (directory / "tokenizer-symbols-demangled.txt").read_text(encoding="utf-8").splitlines()
    for raw, demangled in zip(left, right, strict=True):
        raw_fields = raw.split(maxsplit=2)
        demangled_fields = demangled.split(maxsplit=2)
        if raw_fields[:2] != demangled_fields[:2]:
            raise ValueError("Raw and demangled symbol tables disagree")
        result[raw_fields[2]] = demangled_fields[2]
    return result


def samples(path, symbols):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as source:
        current = None
        for line in source:
            if header := HEADER.match(line):
                if current is not None:
                    yield current
                pid, tid, seconds, ns, period = map(int, header.groups())
                current = (pid, tid, seconds * 1_000_000_000 + ns, period, [])
            elif current is not None and (frame := FRAME.match(line)):
                name, dso = frame.groups()
                displacement = None
                if location := OFFSET.match(name):
                    name, raw_offset = location.groups()
                    displacement = int(raw_offset, 16)
                if dso.endswith("/tokenizers.abi3.so"):
                    name = symbols.get(name, name)
                current[-1].append((name, dso, displacement))
        if current is not None:
            yield current


def native_stage(frames):
    for symbol, _, offset in frames:
        if "::encode_sequence_with" in symbol:
            if offset is not None:
                for stage, ranges in PIPELINE_RANGES.items():
                    if any(start <= offset < end for start, end in ranges):
                        return stage
        if "normalizer::" in symbol or "unicode_normalization::" in symbol or "hf_avx512_nfc_prefix" in symbol:
            return "nfc"
        if "SpecialSegmentIterator" in symbol or "AddedVocabulary" in symbol:
            return "special"
        if any(name in symbol for name in ("bitcannon::", "hf_avx512_fused_blocks", "PreTokenizer>::pre_tokenize")):
            return "pretoken"
        if "merge_word" in symbol or "models::bpe::merge_" in symbol:
            return "bpe_merge"
        if any(name in symbol for name in ("WordCache>::", "word_cache::", "bucket_vocab_store::key_and_hash")):
            return "word_cache"
        if "::fold_id_keyed" in symbol:
            return "static_vocab"
        if any(name in symbol for name in ("PipelineTokenizer>::post_process", "pipeline::post_processor::", "RawVec<tk_encode::tokenizer::pipeline::PipelineToken>>::grow_one")):
            return "native_write"
    return "native_other"


def profile(directory):
    capture = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
    with (directory / "tokenizers.abi3.so").open("rb") as binary:
        assert file_digest(binary, "sha256").hexdigest() == capture["binary_sha"] == ELF_SHA
    windows = [json.loads(line) for line in (directory / "windows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(windows) == capture["validated_requests"] == 5 * capture["blocks"]
    starts = [r["start_ns"] for r in windows]
    for index, row in enumerate(windows):
        assert row["tokens"] == 524288
        assert row["start_ns"] < row["encode_end_ns"] < row["output_end_ns"]
        if index:
            assert windows[index - 1]["output_end_ns"] < row["start_ns"]

    symbols = load_symbols(directory)
    counts = Counter()
    weights = Counter()
    wall_by_block = defaultdict(list)
    top_leaves = defaultdict(Counter)
    stage_counts_per_request = defaultdict(Counter)
    raw_count = 0
    excluded = 0
    kernel_ids = 0
    for pid, tid, ts, period, frames in samples(directory / "perf-script.txt.gz", symbols):
        raw_count += 1
        index = bisect_right(starts, ts) - 1
        if index < 0 or ts >= windows[index]["output_end_ns"] or windows[index]["pid"] != pid:
            excluded += 1
            continue

        output = ts >= windows[index]["encode_end_ns"]
        stage = "python_ids" if output else native_stage(frames)
        leaf, dso, _ = frames[0] if frames else ("[no frame]", "", None)
        counts[stage] += 1
        weights[stage] += period
        stage_counts_per_request[index][stage] += 1
        top_leaves[stage][leaf] += 1
        if output and dso.startswith("[kernel"):
            kernel_ids += 1

    assert raw_count > excluded
    assert len(stage_counts_per_request) == len(windows)
    assert all(c["python_ids"] > 0 for c in stage_counts_per_request.values())
    log = (directory / "perf-record.log").read_text(encoding="utf-8")
    match = re.search(r"\((\d+) samples\)", log)
    assert match and raw_count == int(match[1]), (raw_count, match)
    for window in windows:
        start, encode, output = (window[k] for k in ("start_ns", "encode_end_ns", "output_end_ns"))
        wall_by_block[window["block"]].append(((encode - start) / 1e6, (output - encode) / 1e6, (output - start) / 1e6))
    assert all(len(block) == 5 for block in wall_by_block.values())

    total = sum(weights.values())
    rows = [
        {
            "stage": stage, "label": label, "samples": counts[stage],
            "task_clock_ns": weights[stage], "share_pct": 100 * weights[stage] / total,
            "estimated_cpu_ms_per_request": weights[stage] / (1e6 * len(windows)),
        }
        for stage, label in STAGES
    ]
    return {
        **capture, "raw_samples": raw_count, "excluded_samples": excluded,
        "profile_samples": sum(counts.values()), "profile_task_clock_ns": total,
        "python_ids_kernel_leaf_samples": kernel_ids,
        "wall_p50_ms": {
            name: median(median(row[part] for row in block) for block in wall_by_block.values())
            for part, name in enumerate(("encode", "ids", "total"))
        },
        "stages": rows,
        "top_leaf_symbols": {stage: counts.most_common(12) for stage, counts in top_leaves.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = profile(args.directory)
    (args.directory / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.directory / "stages.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(result["stages"][0]))
        writer.writeheader()
        writer.writerows(result["stages"])
    print(json.dumps({k: v for k, v in result.items() if k != "top_leaf_symbols"}, indent=2))


if __name__ == "__main__":
    main()
