# Nine-cell screen for upstream tokenizer changes

See the [eight-key hot queue experiment](queue8/README.md) for the dual-host
run against upstream c5665e3c, including native batch results and ID checks.

This is a project acceptance matrix, not an extra Hugging Face requirement. Follow
[CONTRIBUTING.md](../../CONTRIBUTING.md) for a focused contribution. Report
[tokbench](https://github.com/huggingface/tokbench) before and after on the same
host with the engine, model, CPU, OS and compiler identified. Keep unrelated
features, benchmark-specific environment variables and machine bindings out of
the library diff. Start a new candidate from upstream main, refresh the baseline
before submission, and keep the RC5 combination as a separate experiment.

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

The report gives median paired relative latency reduction across blocks and
a percentile interval from 5,000 paired block resamples. Positive means faster.
Require both P50 and P99 lower bounds to be nonnegative in every cell. An upper
bound below zero flags a regression. An interval crossing zero stays unresolved.
A nonzero exit holds the candidate. These exploratory intervals describe block
variation only, without a simultaneous confidence guarantee across the matrix.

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
   time to first token and time per output token. Hold a candidate if any
   cell regresses or evidence is inconclusive. A service measurement cannot
   replace upstream tokbench evidence, and vice versa.
