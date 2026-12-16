# Eight inline BPE hot keys on upstream main

Latest [English batch breakdown and isolation retest](batch-trace/README.md)
holds the isolated candidate for EPYC English 16 KiB batch throughput.

Follow-up: [reuse the existing hot vector](reuse/README.md). The short
English batch loss on Kunpeng is within noise in that version. Long
English batch throughput on EPYC still blocks a PR.

See the [calibrated PR decision](calibrated/README.md) and the
[RC5 comparison and English path analysis](diagnosis/README.md).
The original strict two-arm screen below passed four of nine latency cells
on both machines. Its requirement for nonnegative confidence bounds has been
superseded by the project's measured-noise rule. No service-level improvement
is claimed.

[Patch](queue8.patch) from local commit `5ed5fec048d3a81bb371383e800c5ea28f1a170c`
against [c5665e3c](https://github.com/huggingface/tokenizers/commit/c5665e3c13f381d2cf619152d984951c3b2fa86e).
The sole changed file is tk-encode/src/models/bpe/merge_hot_cold_queue.rs.
The baseline pushes every newly generated neighbor pair into a min-heap.
The candidate stores up to eight packed rank/index keys inline. Slot zero
holds the minimum. A pop replaces it with the last key and searches the live
prefix for the next minimum. On the ninth push all keys spill into the existing
heap until it drains. This costs 72 additional bytes of fields on 64-bit
targets and trades heap operations for a bounded scan. The sorted initial
pairs and tie order are unchanged. No special case for a script or CPU.

## Results

Each latency cell gives paired P50 / P99 latency reduction in percent. Batch
columns show median paired throughput change in percent. Higher is better.
Each comparison uses 10 alternating blocks. See [measurement protocol](../README.md).

| Input | Bytes | EPYC 9654 | Kunpeng 950 | EPYC batch | Kunpeng batch |
|---|---:|---:|---:|---:|---:|
| Chinese | 512 | +2.96 / −0.19 | +3.70 / −0.76 | −0.23 | +3.93 |
| Chinese | 16384 | +4.22 / +5.55 | +4.41 / +3.51 | +0.75 | +2.34 |
| Chinese | 262144 | +3.81 / +3.70 | +3.92 / +3.85 | +0.92 | +3.96 |
| English | 512 | +1.54 / −0.10 | −0.35 / +0.97 | +1.22 | +0.02 |
| English | 16384 | +0.63 / −1.14 | +0.73 / +0.76 | +1.01 | −0.51 |
| English | 262144 | +0.38 / −1.20 | +0.78 / +0.96 | −0.37 | −1.06 |
| Derived mix | 512 | +2.17 / +0.76 | +3.03 / +0.90 | +0.87 | +3.09 |
| Derived mix | 16384 | +3.23 / +2.55 | +3.27 / +2.04 | −0.82 | +1.72 |
| Derived mix | 262144 | +3.28 / +2.93 | +3.07 / +3.24 | +1.46 | +1.18 |

EPYC English 16 KiB P99 first regressed 1.14% (interval for reduction
−6.51% to −0.21%). A separate 40-block AB/BA repeat returned −0.03%
[−0.98%, +0.89%]. Kunpeng English 512 B P50 returned 0.00% [−0.47%,
+0.46%] in 40 more blocks. Neither repeat replaces a first-screen cell.
English is a useful next profiling target. Measure queue occupancy, spill and
pop counts before attributing differences to heap maintenance.

Standard tokbench measure encode (one run per build, five reps, MB/s):

| Corpus | EPYC baseline → candidate | Kunpeng baseline → candidate |
|---|---:|---:|
| Chinese | 28.62 → 29.98 | 25.14 → 26.22 |
| English | 127.19 → 129.14 | 119.53 → 119.55 |
| Derived mix | 45.13 → 47.40 | 39.72 → 41.07 |

All reference-engine hashes matched. The latency checker compared complete
ID streams between builds for every document and the warm-up. SHA-256
digests also matched between hosts. On x86, tk-encode passed 248 unit tests
with 1 ignored, including the heap differential test. Both hosts ran batch
checks against their own serial path, outside the timed interval.

## Replay and scope

Use the same Qwen2.5 model, corpora and tokbench revision as the parent
protocol. Apply queue8.patch only to the candidate. Point both pipeline
adapters at their respective local crates. Build with Rust 1.100.1,
`cargo build --release --locked --target "$TARGET" -p tokbench --features pipeline`.
Use separate target directories. Build ../batch.rs alongside ../ids.rs
as a tk-serialize example using the same feature list and target.
Both machines ran openEuler 24.03 LTS-SP3. Targets were x86_64-unknown-linux-gnu
and aarch64-unknown-linux-gnu (+crc, Zig cross-link to glibc 2.34).
No host-wide tuning or exclusivity. Single CPU and batch bindings were
80 / 80-83 on node 3 for EPYC, 226 / 226,228,230,232 on node 2 for Kunpeng.

Place the baseline binaries in a clean run directory as base-ARCH,
base-ARCH-ids and base-ARCH-batch, where ARCH is the output of uname -m.
Use cand- instead of base- for the candidate. Provide the data directory
as in the parent protocol. Set CPU, GROUP and NODE to free resources
then run bash with the absolute path of replay.sh. The wrapper reproduces
the original sequence including the targeted repeat. Copy the resulting
JSON beside audit.py and run the [calibration procedure](../README.md).
Copy meta.json and triples.jsonl to calibrated/ARCH. Run
`python3 -B audit.py` to verify the manifests and evaluate the two hosts.
Only the calibrated measurements determine the performance exit code.

Native batch means four documents per call capped at four threads, one warm-up
batch, then 250, 62 or 3 timed batches per block. The interval covers
Tokenizer::encode(...).wait(), excluding input cloning and ID checks.
Few long observations limit precision. No Python conversion, chat template,
HTTP queue, accelerator or vLLM engine was timed. The change is in shared BPE
code, but a serving claim still requires a verified backend and mixed-load test.

[EPYC data](x86_64.json) · [Kunpeng data](aarch64.json) · [Audit](audit.py)
