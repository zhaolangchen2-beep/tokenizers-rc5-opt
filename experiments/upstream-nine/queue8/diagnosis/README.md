# Where the eight-key queue helps

The hypothesis that upstream main systematically reduces the queue benefit was
not reproduced. The queue file and the 24/8 byte gates are identical in stock
RC5 (1915b16c) and main (c5665e3c). Both received the same [patch](../queue8.patch).
The earlier 512K RC5 comparison used an optimized single-key queue as the
control, 8 cores / 16 threads, different inputs and a Python API. The parent
tokbench screen uses a single CPU and the original upstream heap.

## Paired diagnostics

Qwen2.5, fixed public inputs from [the parent protocol](../../README.md),
10 alternating forward/reverse blocks. Each build used its own locked Rust
workspace, 1.100.1, release, one pinned CPU. AB pairs use the median of
per-block P50 latency reductions. The native probe measures encode_into only.
Its output digest includes lengths and IDs outside the timer. It does not copy
IDs into the separate tokbench output buffer inside the timer. These numbers
diagnose version effects and are not PR headline results.

| Language and size | EPYC RC5 → main gain (%) | Kunpeng RC5 → main gain (%) |
|---|---:|---:|
| Chinese 512 B | 0.55 → 1.00 | 3.84 → 3.52 |
| Chinese 16 KiB | 0.98 → 1.60 | 4.18 → 3.89 |
| Chinese 256 KiB | 1.35 → 2.08 | 4.26 → 4.30 |
| English 512 B | −1.88 → −0.39 | −0.40 → −0.45 |
| English 16 KiB | −0.53 → −1.30 | 0.03 → −0.22 |
| English 256 KiB | −1.81 → −0.30 | −0.20 → −1.18 |
| Mixed 512 B | −0.04 → −0.18 | 3.01 → 1.62 |
| Mixed 16 KiB | 0.90 → 0.94 | 3.24 → 3.14 |
| Mixed 256 KiB | 0.97 → 0.44 | 3.16 → 4.03 |

All 18 paired differences in gain have bootstrap intervals spanning zero.
This does not establish equivalence. On Kunpeng, separate perf runs on 432
warm Chinese 256 KiB encodes per build sampled merge_word at 76.74% / 75.44%
of user cycles for RC5 / main and 74.58% / 74.69% with inline keys. This
symbol includes conversion and merge work. It does not isolate heap costs.

## Work actually executed

Counters from instrumented x86 copies, after warm-up and model loading.
Timing builds have no counters. Counts cover 250 measured 16 KiB documents.

| main corpus | Spans | Direct vocabulary folds | Queue words | Multipass words | Hot pushes |
|---|---:|---:|---:|---:|---:|
| English | 851533 | 803658 | 329 | 30562 | 2997 |
| Chinese | 260541 | 110920 | 113426 | 15787 | 1216694 |
| Mixed | 590246 | 483737 | 60103 | 27873 | 598376 |

[PR 2765](https://github.com/huggingface/tokenizers/pull/2765) put vocabulary
folding ahead of cache lookup. In RC5 the same English inputs produced only
28,728 direct folds because cache hits could return earlier. Queue work stayed
at 329 words and 2,997 pushes. Of those 329 words only 16 used the ASCII gate.
Chinese RC5 had 113,504 queue words and 1,217,121 pushes. The opportunity for
English lies primarily in paths before queue processing. Frequency is not CPU cost.

The count arrays store spans, folds, non-inline cache hits, queue words, ASCII
multipass words, ASCII queue words, total multipass words, hot pushes, nine
pre-push queue depth bins (0 to 7 and 8+), keys transferred during overflow
(divide by 8 for spills), inline pops and heap pops.

## English adaptation screen

Each variant is independent relative to main plus eight inline keys. Values
are native English P50 changes in percent for short / medium / long inputs.

| Variant | EPYC | Kunpeng |
|---|---:|---:|
| ASCII threshold 24 → 12 | −0.94 / −0.79 / −1.40 | −1.47 / −1.13 / −1.85 |
| 128-entry exact one-byte fold index | −0.13 / −0.47 / −1.23 | +5.45 / +3.32 / +2.48 |
| 4096-slot short-key table with full-key check | −12.24 / −7.23 / −6.63 | −6.65 / −5.65 / −5.07 |

Keep none of these variants. On Kunpeng, a separate 10-block tokbench
[confirmation](arm/single-tokbench.jsonl) of the one-byte index against the
same eight-key baseline measured English +1.16%, +0.67%, +0.52% and Chinese
512 B −0.72% [−0.87%, −0.36%]. All nine ID comparisons matched.
The native screen and tokbench differ in harness, compilation context and
run conditions. Neither identifies a single cause for the differing margins.

## Reproduction

Run `python3 analyze.py` to check diagnostic digests and recompute the table
and intervals. Run `python3 ../../report.py arm/single-tokbench.jsonl 10`
from this directory for the separate confidence screen. Exit 1 is expected.

For a new native run, use a disposable directory with data and fixtures as in
the parent protocol. fixtures points to the three text files produced by
matrix.py. Run `bash /path/to/prepare.sh /path/to/tokenizers` on a native
host with the Rust toolchain and dependencies. Then use numactl to run
`bash /path/to/run.sh pair rc rc8 main main8` and
`bash /path/to/run.sh adapt main8 gate single short`, followed by
`python3 /path/to/summarize.py`. Run rcstat.bin and mainstat.bin with
argument 0 for counters. Never use their latencies. This run used CPU 80
on EPYC and CPUs 226 and 242 respectively for the two Kunpeng matrices.
The latter ran concurrently on separate L3 groups. The independent tokbench
check ran afterwards on CPU 226. No exclusivity was guaranteed. Arm was
cross-compiled for aarch64-unknown-linux-gnu with +crc and glibc 2.34.
The perf probe uses hot.rs in place of probe.rs with symbols retained,
switching set_max_threads to set_num_threads for RC5. See arm/sample.sh for
the capture procedure. All variants are experimental. No vLLM timing was made.
