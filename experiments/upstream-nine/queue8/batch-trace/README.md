# English batch investigation | Hold 88ce0c21

One of 54 combinations fails. EPYC English 16 KiB batch throughput fell
1.242% against a 0.399% bound. The paired 95% interval was −1.864% to
−0.759%. The earlier EPYC 256 KiB failure did not recur (+0.073%, 0.999%
bound). Kunpeng passed all cells under the preset rule, but the short
English batch noise bound reached 2.094%. This limits sensitivity.

All six English intervals in the single-executable switch crossed zero.
The EPYC medium trace improved 3.81% where independent binaries regressed.
The trace changes both code layout and workload history. In eight further
paired blocks with the original EPYC binaries, substituting English for
the preceding Chinese fixture changed the medium result from −0.58% to
−0.33%. This substitution alone did not reproduce the positive trace.
The [raw run](x86_64/prior.out) labels the first fixture chinese even in
english-prior. Binary order alternates each block and directory order
reverses every two blocks. Only the second fixture is compared.

The earlier EPYC long gap was in the final task body. Its precise cause
and the new medium regression are unresolved. The evidence does not
isolate an intrinsic cost of the eight-key algorithm. Varying link layout
across independent builds and sampling front-end stalls on uninstrumented
workers could distinguish code placement effects from scheduling noise.

## Decision on the isolated queue

Formal builds use [isolate.patch](isolate.patch) alone against c5665e3c.
The baseline is the upstream heap. The change combines eight-key reuse
with a separate function for queue construction and merging. The candidate
passed 249 tk-encode unit tests on EPYC with one ignored test.
IDs were compared with the reference engines and between architectures.

### Standard tokbench encode throughput

Five reps per corpus. Values in MB/s. These are single-CPU measurements.

| Host | Chinese | English | Derived mix |
|---|---:|---:|---:|
| EPYC 9654 | 29.03 → 29.98 | 131.83 → 132.73 | 46.17 → 46.79 |
| Kunpeng 950 | 24.53 → 25.37 | 101.35 → 107.92 | 38.23 → 38.44 |

### Nine-case gate

Improvement / allowed loss in percent. Positive is faster. Lengths are bytes.
12 balanced latency blocks and 24 batch blocks, with unchanged A/A calibration.
The largest latency size has just 18 observations per block, limiting P99 precision.
Rows marked repeat remain on hold. These are native Rust results, not vLLM.

#### [x86_64](x86_64/)

| Case | P50 | P99 | Four-document batch | Hold reason |
|---|---:|---:|---:|---|
| chinese-512 | +2.649% / 0.199% | +1.745% / 1.984% | +0.678% / 0.425% | Pass |
| chinese-16384 | +2.668% / 0.357% | +3.123% / 1.589% | +1.037% / 0.691% | Pass |
| chinese-262144 | +1.675% / 0.164% | +2.451% / 0.286% | +0.419% / 0.685% | Pass |
| english-512 | +1.311% / 0.656% | +2.193% / 4.334% | -0.564% / 0.612% | Pass |
| english-16384 | -0.040% / 0.356% | -0.556% / 1.878% | -1.242% / 0.399% | batch_rate regression |
| english-262144 | +1.037% / 0.532% | -0.255% / 0.718% | +0.073% / 0.999% | Pass |
| mixed-512 | +2.902% / 1.421% | +0.342% / 2.063% | +0.362% / 0.369% | Pass |
| mixed-16384 | +2.323% / 0.260% | +1.659% / 0.820% | +0.657% / 0.310% | Pass |
| mixed-262144 | +0.778% / 1.499% | +1.792% / 1.648% | +1.508% / 0.701% | Pass |

- english-16384 batch_rate -1.242% noise 0.399% CI [-1.864, -0.759] regression

#### [aarch64](aarch64/)

| Case | P50 | P99 | Four-document batch | Hold reason |
|---|---:|---:|---:|---|
| chinese-512 | +1.951% / 1.274% | +0.364% / 3.992% | +2.417% / 1.529% | Pass |
| chinese-16384 | +3.811% / 0.582% | +3.689% / 1.933% | +1.466% / 0.771% | Pass |
| chinese-262144 | +3.429% / 1.176% | +3.135% / 1.445% | +2.887% / 1.296% | Pass |
| english-512 | +0.012% / 1.059% | -2.571% / 3.220% | -0.395% / 2.094% | Pass |
| english-16384 | +0.213% / 1.817% | +0.061% / 2.797% | -0.161% / 1.137% | Pass |
| english-262144 | +0.759% / 2.040% | +0.512% / 1.037% | -0.971% / 1.121% | Pass |
| mixed-512 | +3.985% / 0.646% | +3.064% / 2.890% | +2.302% / 2.822% | Pass |
| mixed-16384 | +3.191% / 0.857% | +2.640% / 1.315% | +1.128% / 0.810% | Pass |
| mixed-262144 | +3.330% / 0.651% | +2.953% / 1.640% | +1.322% / 0.564% | Pass |


## One binary, two queue implementations

Paired rate change in percent with per-case 95% bootstrap intervals, resampling
12 process pairs 10,000 times. These are exploratory intervals, not the
A/A-based acceptance gate. Both modes use the same executable on each host.
All timing builds used serial ID checks outside the timed call unless noted.

| Case | EPYC 9654 | Kunpeng 950 |
|---|---:|---:|
| chinese-512 | +2.21 [+1.80, +2.71] | +3.17 [+1.79, +5.23] |
| chinese-16384 | +2.77 [+1.88, +3.92] | +3.12 [+1.87, +4.30] |
| chinese-262144 | +1.62 [-0.59, +4.23] | +4.11 [+2.89, +4.85] |
| english-512 | +0.01 [-0.58, +1.08] | -0.20 [-2.10, +3.21] |
| english-16384 | +0.43 [-0.75, +0.98] | +1.35 [-1.55, +2.46] |
| english-262144 | +1.05 [-0.44, +1.85] | +0.58 [-1.63, +2.68] |
| mixed-512 | +1.65 [+0.66, +2.00] | +3.08 [-0.69, +8.25] |
| mixed-16384 | +2.03 [+1.00, +2.77] | +2.91 [+0.81, +4.58] |
| mixed-262144 | +1.68 [+1.46, +2.05] | +1.90 [+1.52, +4.54] |

## Candidate trace on EPYC

The additional isolated-candidate trace uses the same procedure as the
vector trace below. Each row compares the means per four-document batch,
summarized over blocks. Times are microseconds.

| Bytes | Reference | Pre main → isolated | Work main → isolated | Tail main → isolated | Paired rate |
|---|---|---:|---:|---:|---:|
| 512 | interleaved | 0.00 → 0.00 | 17.94 → 17.65 | 0.11 → 0.11 | +2.46% |
| 512 | precomputed | 0.00 → 0.00 | 16.81 → 16.44 | 0.10 → 0.10 | +2.13% |
| 16384 | interleaved | 6.76 → 6.62 | 150.09 → 145.76 | 0.77 → 0.76 | +3.81% |
| 16384 | precomputed | 6.20 → 6.14 | 142.67 → 138.48 | 0.73 → 0.73 | +2.81% |
| 262144 | interleaved | 23.08 → 22.63 | 2106.85 → 2051.82 | 0.48 → 0.77 | +2.39% |
| 262144 | precomputed | 20.97 → 21.23 | 2079.20 → 1994.91 | 0.59 → 0.61 | +2.52% |

## English batch screens

Each cell gives median paired throughput changes for 512 B / 16 KiB / 256 KiB
in percent. These eight-block screens are exploratory. See below for patch details.

| Change | EPYC | Kunpeng |
|---|---:|---:|
| f0 | +0.11 / -0.52 / -1.07 | -2.13 / -0.16 / -1.05 |
| f8 | -0.70 / -0.36 / -1.80 | +0.24 / -0.48 / +0.20 |
| res0 | -1.22 / +0.03 / +0.78 | -0.23 / -1.17 / -1.80 |
| res8 | -1.07 / -0.89 / -0.18 | -0.27 / +0.01 / -0.56 |
| iso0 | -0.56 / -2.01 / -2.17 | +0.11 / -0.96 / +0.45 |
| iso8 | -0.05 / -1.33 / -1.07 | -1.99 / +1.26 / -0.51 |

## Why split the timing

In upstream c5665e3c, pipeline/parallel.rs sets PARALLEL_MIN_BYTES to 8192.
Four 512 B inputs take the blocking branch. In that case encode handles all
four inputs serially. The final wait collects the results. The two larger
English cases ran four tasks. Measuring wait alone would count most worker
execution as waiting.

The [trace](trace.patch) compares main with [vector reuse](../reuse/reuse.patch)
on the same public English text. Mode 0 recomputes serial IDs after every batch.
Mode 1 computes them before the cell. Both compare all IDs outside the timer.
Changing reference placement also changes memory use and time between calls.
Eight alternating process pairs each run modes 0, 1, 1, 0. The instrumented
binary is separate from the acceptance builds. Task timestamps are indexed
by task number, not thread. This isolated probe assumes only a single batch
is in flight and asserts four recorded tasks in the streaming cases.

For each batch the latest recorded task finish defines a wall-clock split.
Pre includes planning, dispatch, scheduling, scratch acquisition and time to
claim that task. Work includes the task body, reconstruction and possible
preemption. Tail includes publication and result collection. These values
measure wall time, not CPU cycles or pure wake latency. Other workers overlap.
For short inputs work is the blocking call. Trace rows contain block, build,
mode, width, batches, token count, elapsed ns and six totals in ns
(pre, work, tail, encode call, wait, mean task time). Summaries take medians
over the two repetitions and then over blocks. Columns are summarized
separately and may not add up. Throughput changes use paired ratios.

### Original reference placement, microseconds per four documents

| Host | Bytes each | Pre main → reuse | Work main → reuse | Tail main → reuse | Paired rate |
|---|---:|---:|---:|---:|---:|
| EPYC | 512 | 0 → 0 | 17.79 → 17.70 | 0.11 → 0.11 | +0.61% |
| EPYC | 16384 | 6.66 → 6.73 | 148.64 → 148.38 | 0.75 → 0.76 | −0.03% |
| EPYC | 262144 | 23.41 → 23.03 | 2083.45 → 2111.41 | 0.53 → 0.51 | −1.30% |
| Kunpeng | 512 | 0 → 0 | 20.92 → 21.09 | 0.11 → 0.10 | +0.08% |
| Kunpeng | 16384 | 8.10 → 11.99 | 181.05 → 180.53 | 1.24 → 1.21 | −2.22% |
| Kunpeng | 262144 | 59.35 → 59.09 | 2621.98 → 2641.36 | 2.31 → 2.23 | +0.31% |

On EPYC the long English gap persisted with precomputed reference IDs
(−1.07%, last task body 2045.35 → 2066.11 µs). The mean of the four task
times changed less (1852.73 → 1860.06 µs). On Kunpeng the medium gap
shrank to −0.24%, with pre 7.39 → 7.35 µs. This suggests sensitivity to
inter-batch activity. It does not establish a scheduler bug. The prior
[formal screen](../reuse/README.md) did not confirm a Kunpeng medium loss.

## Experiments

Eight diagnostic blocks per host use native batch rates. Each row is a separate
comparison with main. A suffix of 0 means the stock heap, 8 means the
minimum-first vector. The [fold experiment](fold.patch) combined key equality
and fold eligibility. The [capacity experiment](capacity.patch) guaranteed
space for one ID per remaining span after expansions. Neither reliably improved
English on both machines. Keep both out of the candidate. The isolated build
moves conversion and queue processing together into a non-inlined function.
The full candidate is [isolate.patch](isolate.patch). For the heap-only
control apply just its model.rs diff.

In the EPYC batch binaries, nm reports 22,446 bytes for main merge_word,
24,305 for vector reuse, and 9,635 for each isolated build. The ordered
objdump mnemonic sequences of merge_word match between the two isolated
builds. Those of encode_sequence_into match across all four. This comparison
does not cover instruction addresses, operands, alignment or cache behavior.

## Replay

Use the [original build settings](../README.md#replay-and-scope), Rust 1.100.1,
Qwen2.5, openEuler 24.03 LTS-SP3, and the [same fixtures and gate](../../README.md).
Control binaries match the preceding run. The tokbench adapter prints a
hard-coded 5bd5a429 label. Both changed source hashes were checked against
the patch applied to c5665e3c. The EPYC host also built AArch64 (+crc).
Use separate Cargo target directories for each variant. Do not combine
diagnostic patches with the formal candidate. Keep CPUs 80–83 on node 3
and 226,228,230,232 on node 2 respectively. The first CPU is the latency CPU.
Hosts were shared and Kunpeng had other work running. No system settings changed.

- For tracing, apply trace.patch to main and separately to main plus reuse.patch.
  Build trace like the [batch example](../../batch.rs) and pass the same model
  and fixture directory. Prefix each output row with block and tbase or tv2.
- For the shared binary, apply [dual.patch](dual.patch) on top of reuse.patch.
  Run the unmodified batch example in fresh processes with QUEUE_MODE=heap
  or QUEUE_MODE=eight, alternating order across 12 blocks. Prefix each row
  with block and mode. Both use the same code outside queue processing.
  The switch is read once per process and checked at queue entry. This
  diagnostic changes code generation and is not a substitute for stock main.
- For acceptance, apply only isolate.patch to main. Run tokbench measure encode
  with pipeline and hf-tokenizers, five repetitions, all three corpora.
  Run noise.py and batch_repeat.py as described in the parent protocol.
  The raw files in each architecture directory retain all blocks.

From this directory run the following commands. A performance hold returns
1 after the ID cross-check. Any invalid record raises an error.

```sh
python -B test_breakdown.py
python -B breakdown.py x86_64/trace.out aarch64/trace.out
python -B check.py
```
