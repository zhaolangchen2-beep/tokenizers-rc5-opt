# Eight-key hot vector | Hold

[Patch](reuse.patch) against upstream c5665e3c, local tip a2e85f68.
The [first candidate](../calibrated/README.md) added 72 bytes to per-thread
scratch. This version uses the existing hot vector. With up to eight keys it
keeps the minimum first, swaps in the tail on removal and scans for the next
minimum. A ninth push sorts the first eight to establish the heap invariant.
A heap can shrink to eight with no conversion. Repeated crossings can pay
the sort repeatedly. A differential test and a separate threshold-cycle test
cover this behavior. No language or architecture switches.

## Decision

The original Kunpeng short English batch loss is now within the control
bound, but EPYC long English batch throughput regressed. Keep the patch
experimental. Chinese and mixed gains cannot compensate for a failed cell.

Use the [same builds and placement](../README.md#replay-and-scope) with
reuse.patch alone on main. Rust 1.100.1, Qwen2.5, openEuler 24.03 LTS-SP3.
EPYC built both targets and passed 249 tk-encode unit tests with 1 ignored.
The raw tokbench pipeline label 5bd5a429 is hard-coded in its adapter.
The 117 source files under tk-encode, tk-convert and tk-serialize were
checked against c5665e3c and the patched tree respectively, normalizing CRLF.
The six control executable hashes across both hosts match the previous run.
There was no exclusive reservation. An unrelated Python task was observed
on CPU 228 during Kunpeng confirmation. Overlap with a timed call is unknown.
All blocks are retained. Recheck on idle hardware before attributing small
differences to the algorithm. These measurements do not cover vLLM.

Run the [calibrated protocol](../../README.md#calibrated-check) with the
batch confirmation on each host. Run `python -B queue8/reuse/audit.py`
from upstream-nine to check the archived data. A performance hold exits 1
after ID verification. Standard tokbench measure encode used five reps,
one CPU and hf-tokenizers as the reference. Values in MB/s.

| Host | Chinese | English | Derived mix |
|---|---:|---:|---:|
| EPYC 9654 | 29.16 → 29.84 | 132.61 → 133.93 | 45.84 → 46.78 |
| Kunpeng 950 | 24.77 → 25.75 | 117.44 → 120.67 | 39.55 → 40.62 |

## Nine-case decision

Each entry is improvement / noise bound in percent, positive is faster.
Single CPU P50 and P99 use 12 blocks. Four documents on four cores use
24 blocks for throughput. Lengths are input bytes. P99 at 256 KiB has
only 18 observations per block.

### [x86_64](x86_64/)

| Case | P50 | P99 | Batch throughput | Hold reason |
|---|---:|---:|---:|---|
| chinese-512 | +2.380% / 0.313% | +3.070% / 1.001% | +1.387% / 0.330% | Pass |
| chinese-16384 | +3.370% / 0.291% | +2.588% / 0.526% | +1.813% / 0.681% | Pass |
| chinese-262144 | +3.151% / 0.251% | +2.816% / 0.325% | +0.554% / 1.122% | Pass |
| english-512 | -0.264% / 0.782% | +0.800% / 1.158% | -1.112% / 0.500% | batch_rate repeat |
| english-16384 | +0.340% / 0.360% | -0.687% / 1.257% | -1.640% / 1.183% | batch_rate repeat |
| english-262144 | +0.660% / 0.517% | -0.196% / 0.536% | -1.718% / 1.019% | batch_rate regression |
| mixed-512 | +2.031% / 0.532% | +2.436% / 1.995% | +0.867% / 0.385% | Pass |
| mixed-16384 | +2.766% / 0.322% | +1.366% / 1.046% | +1.807% / 0.525% | Pass |
| mixed-262144 | +2.301% / 0.707% | +1.778% / 0.574% | +1.854% / 0.398% | Pass |

- english-512 batch_rate -1.112% noise 0.500% CI [-1.494, -0.126] repeat
- english-16384 batch_rate -1.640% noise 1.183% CI [-2.330, -0.239] repeat
- english-262144 batch_rate -1.718% noise 1.019% CI [-3.039, -1.324] regression

### [aarch64](aarch64/)

| Case | P50 | P99 | Batch throughput | Hold reason |
|---|---:|---:|---:|---|
| chinese-512 | +2.313% / 0.198% | +0.362% / 0.811% | +3.582% / 0.370% | Pass |
| chinese-16384 | +2.901% / 0.414% | +3.067% / 0.545% | +2.807% / 0.591% | Pass |
| chinese-262144 | +3.017% / 0.382% | +2.660% / 0.198% | +3.551% / 0.402% | Pass |
| english-512 | +0.574% / 0.464% | -1.712% / 1.525% | -0.007% / 0.245% | p99 repeat |
| english-16384 | +0.761% / 0.719% | +0.294% / 0.605% | -0.350% / 0.546% | Pass |
| english-262144 | +1.188% / 0.417% | +0.894% / 0.370% | -1.138% / 0.664% | batch_rate repeat |
| mixed-512 | +1.974% / 0.350% | +2.653% / 0.709% | +2.882% / 0.478% | Pass |
| mixed-16384 | +2.377% / 0.415% | +2.201% / 0.623% | +2.346% / 0.321% | Pass |
| mixed-262144 | +2.342% / 0.216% | +2.023% / 0.179% | +2.528% / 0.304% | Pass |

- english-512 p99 -1.712% noise 1.525% CI [-2.804, +0.042] repeat
- english-262144 batch_rate -1.138% noise 0.664% CI [-1.449, -0.501] repeat

## Mechanism checks

[Earlier counters](../diagnosis/README.md) put only 329 of 851,533 English
spans through the queue on 16 KiB inputs. That is a single-thread probe,
not a batch CPU percentage. QueueScratch is part of BpeScratch in model.rs.
merge_word also handles multipass words. In the EPYC batch binaries its
symbol size was 22,446 bytes on main, 24,301 for inline storage, 24,305
for reuse and 20,482 with merge_with_queue forced out of line. Binary
layout and shared paths can change without executing the queue itself.

Diagnostic medians below are uncalibrated, eight blocks per comparison.
Numbers within a cell are short / medium / long English throughput changes
against the same main binary in percent. Do not pool these with PR data.
The original text, padding, stack and out-of-line comparisons used separate
runs. The short-word control used the original batch executable with just
the English fixture replaced by `b" ".join(re.findall(rb"[A-Za-z]{1,6}", text))`
on fixture bytes. With at most six ASCII letters and a space, these inputs
stay below the queue threshold. This changes text and token distribution.
A discarded first padding build had reused a dependency. The recorded padding
control is a verified recompile of main with only a nine-u64 dummy field.

| Input and change | EPYC 9654 | Kunpeng 950 |
|---|---:|---:|
| Original, inline | +1.01 / -0.00 / -1.86 | -0.85 / -0.87 / -1.63 |
| Original, vector prototype | +1.00 / -0.47 / -0.67 | -0.04 / +0.29 / -0.63 |
| Original, padding only | -0.02 / -0.29 / -1.15 | +2.13 / +0.85 / -0.24 |
| Original, local array | +0.45 / -0.14 / -1.49 | -0.17 / -0.27 / -0.35 |
| Original, vector with inlining disabled | +0.17 / -1.72 / -0.14 | +0.79 / -0.97 / -0.22 |
| Short words, inline | +0.59 / -1.40 / -0.22 | +0.38 / -1.28 / -1.52 |
| Short words, vector | +1.15 / -1.40 / -0.13 | -0.58 / -0.36 / -1.08 |
| Short words, padding only | +0.73 / +1.33 / +1.33 | +2.07 / +1.09 / -0.64 |

The padding-only control does not reproduce a consistent short-input loss.
The EPYC medium slowdown can appear even on the short-word control.
Outlining reduces code size but still leaves a medium English loss in the
screen. These observations weaken a pure queue-work explanation. They
do not establish a cache miss or scheduling cause. To separate them, collect
per-worker time and wait time on the same batch, with and without the
interleaved serial verification pass. Keep correctness checks outside
timing and keep the current acceptance protocol unchanged.
