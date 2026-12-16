# Qwen regression gate for upstream tokenizer changes

Start with the [cross-model performance matrix](../upstream-matrix/README.md).
This directory supplies its nine-case Qwen regression gate. For current
queue results see the [isolated queue retest](queue8/batch-trace/README.md).

See the [eight-key hot queue experiment](queue8/README.md) for the dual-host
run against upstream c5665e3c, including native batch results and ID checks.

## Performance PR acceptance

1. Follow the [upstream contribution guide](https://github.com/huggingface/tokenizers/blob/main/CONTRIBUTING.md#claiming-a-performance-improvement).
   Include before and after [tokbench](https://github.com/huggingface/tokbench)
   results on the same machine in the PR, with CPU model and OS. Output IDs
   must match byte for byte. Keep the implementation focused, add relevant
   tests, and document what makes it faster. Use the current upstream main
   as the PR base. Record both revisions, model, compiler, flags and corpus.
2. The project additionally requires no slowdown beyond measured noise in
   any of the nine cells on either host. Check P50 and P99 single-request
   latency and fixed-budget native batch throughput separately. There is no
   minimum speedup for every cell. Do not offset a regression with gains
   elsewhere. Report the actual improvement supporting the performance claim.

### Calibrated check

Run [noise.py](noise.py) in the same results directory after [queue8/replay.sh](queue8/replay.sh)
or an equivalent experiment with the same binary names, data and latency/fixtures.
Use a new directory for each run. Keep CPU, GROUP and NODE unchanged. The script
rechecks the complete latency ID streams and compares native batch results
to serial IDs. Keep the standard tokbench throughput and reference comparison
alongside this screen.

```sh
python3 "$TOOLS/noise.py" "$CPU" "$GROUP" "$NODE" calibrated
python3 "$TOOLS/report.py" --calibrated calibrated
```

TOOLS points to this folder. A and C are fresh processes using the identical
baseline binary. B is the candidate. The 12 blocks use all six orders twice.
The only source of the noise bound is A versus C in that cell, host and metric.
For a fixed amount of work take log time ratios. Enumerate all 4,096 ways of
swapping A and C within the 12 blocks. The 95th percentile of the absolute
median log ratio gives the control radius. Convert it to a downside percentage
in latency or throughput units. Compare the median B/A log ratio on the same
scale. Positive values indicate improvement.

| Result | Project action |
|---|---|
| Point estimate within the A/A downside bound or better | Pass that metric, even if the interval includes zero |
| Loss exceeds the bound and the 95% paired bootstrap interval also lies entirely beyond it | Hold for a regression |
| Loss exceeds the bound but the interval overlaps it | Repeat on an idle host before deciding |
| Missing cells, changed binaries, or mismatched IDs | Reject the measurement |

The calibrated command exits nonzero on a regression, repeat or invalid run.
Passing indicates no detected beyond-noise loss under these conditions.
The radius describes process-to-process noise for the tested binary and inputs.
It does not cover compiler rebuilds, corpus diversity or a different deployment.
Review unusually noisy cells and report the bounds, especially for P99.
These are cell-level diagnostics with no simultaneous confidence guarantee.

If batch results need confirmation, run `python3 "$TOOLS/batch_repeat.py"`
from the same results directory. This retains all nine cells and checks the
batch executable hashes. Copy repeat.jsonl alongside triples.jsonl. The
calibrated report pools all 24 batch blocks, samples 32,768 deterministic
within-block control swaps, and leaves the 12 latency blocks unchanged.
Keep both runs even when the repeat is less favorable. An unresolved repeat
stays on hold. To inspect the first screen separately, call calibrated(records)
without the repeat argument.

## Inputs

Use [tokbench-corpora at bafa2fb](https://huggingface.co/datasets/huggingface/tokbench-corpora/tree/bafa2fb4795b3bff1ae0c883c9abcb016fdc5964/fixtures)
and [Qwen2.5-7B at d149729](https://huggingface.co/Qwen/Qwen2.5-7B/blob/d149729398750b98c0af14eb82c78cfe92750796/tokenizer.json).
Place chinese.txt and english.txt under data/fixtures and tokenizer.json under
data/models/qwen25. matrix.py checks all three SHA-256 values. Mixed is a derived
stress case, alternating UTF-8-safe pieces of up to 255 bytes per language with
a newline separator. It does not represent naturally occurring bilingual chats.
Do not use the fixed Chinese 512K benchmark as a substitute for any of these cells.

| Per language | Bytes per request | Timed requests per block |
|---|---:|---:|
| Short | 512 | 1,000 |
| Medium | 16,384 | 250 |
| Long | 262,144 | 18 |

Lengths match the byte-based tokbench latency interface. Token counts vary by
language. Each process warms up on a separate document, then measures disjoint
slices in order. Blocks repeat the same slices in new processes. The long-cell
p99 is the maximum of 18 observations, so treat it as a warning signal and obtain
more independent data before making tail-latency claims.

## Reproduce the first screen

[SplitMix64 on EPYC 9654](splitmix-9654.jsonl) is on hold. Run
`python3 -B report.py splitmix-9654.jsonl 10` to reproduce the result.
All nine byte-for-byte checks passed. All nine latency intervals crossed zero
for both percentiles. None demonstrates a regression or qualifies as a pass.
The rows below show paired P50 / P99 reductions. The script exits 1 by design
when the matrix is inconclusive. No Arm or vLLM service measurements are
included in this screen.

| Input | 512 B | 16 KiB | 256 KiB |
|---|---:|---:|---:|
| Chinese | +0.39% / +1.45% | +0.16% / −0.12% | +0.45% / −0.14% |
| English | −0.12% / +2.34% | +0.45% / +0.42% | −0.24% / +1.76% |
| Derived mix | +0.39% / −0.92% | +0.02% / +0.21% | −0.05% / −0.24% |

- tokbench 76d9f254678d52fb7bd8765b7a3af9eb4b91699e, with the existing
  [pipeline adapter update](../../handoff/benchmarks/upstream-contribution/tokbench-pin.patch).
- Tokenizers 5bd5a4299a1da933ea37afd3920e2d987b842ad9 and local candidate
  7895047401ec0e32997a62c3a5863b749ffc5702 (SplitMix64 only). This pair predates
  the main snapshot c5665e3c. Use identical release settings and separate output
  directories. Rebuild the candidate tokbench adapter with its tk-encode,
  tk-serialize and tk-convert dependencies pointed at the candidate checkout.
- Linux, openEuler 24.03 LTS-SP3, EPYC 9654, Rust 1.100.1 for the ID check.
  One logical CPU, no guarantee of exclusivity. Ten alternating AB/BA blocks.
  The original timing binaries are the existing pinned release builds.
- In each disposable Tokenizers source copy place ids.rs in
  tokenizers/tk-serialize/examples, then from the Rust workspace run

```sh
cargo build --release --locked -p tk-serialize --example ids \
  --features normalizers,unicode-scripts,bpe,unigram,wordpiece,wordlevel,parallelism
```

Set BASE and CAND to the two tokbench binaries, BASE_IDS and CAND_IDS to the
corresponding release/examples/ids executables. Set CPU to an available logical
CPU and DATA to the directory above. Run from this folder.

```sh
python3 -B -m unittest test_matrix
taskset -c "$CPU" python3 matrix.py "$BASE" "$CAND" "$BASE_IDS" "$CAND_IDS" "$DATA" run 10
python3 report.py run/results.jsonl 10
```

The latency driver does not populate its verification field. The external
checker compares framed little-endian ID streams, including the warm-up, before
timing each cell. For this model, padding and truncation are disabled. Also
run the standard tokbench encode throughput comparison with the reference
engine before proposing any performance PR. A/B identity alone cannot detect
a bug present in both builds.

The original two-arm command reproduces the historical strict screen. It
required a nonnegative lower confidence bound for each metric. Use its numbers
for diagnosis only. A historical A/B run lacks the control arm needed for the
current PR decision.

## Serving checks required before claiming deployment benefit

1. Verify the actual vLLM version, tokenizer mode, loaded extension and HF
   call path. Capture whether a single encode, batch encode or pretokenized
   input reaches the change. An unused path cannot earn a speedup claim.
2. Replay the same nine cells with valid model context lengths and natural chat
   prompts. Record token count distributions, templates, special tokens,
   truncation and exact IDs. Include Python ID materialization and queue time.
3. Hold total CPU budget, NUMA placement, GPU/NPU, model and output lengths
   fixed. Compare concurrency 1, 4, 16 and 32, including a short/long mix.
   Account for renderer threads and all API processes. Test native batches too.
4. Report request throughput, CPU time/request, tokenizer P50/P95/P99,
   time to first token and time per output token. Apply the same noise rule
   for service claims. A service measurement cannot replace upstream tokbench
   evidence, and vice versa.
