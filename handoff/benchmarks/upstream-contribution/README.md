# Tokenizers upstream benchmarks

The baseline is Tokenizers `5bd5a429`. The SplitMix64 variant, local commit `78950474`, changes the BPE cold-pair prehash and its tests. Build the two source trees with separate Cargo target directories and verify that the resulting binaries have different checksums. [Upstream baseline](https://github.com/huggingface/tokenizers/commit/5bd5a4299a1da933ea37afd3920e2d987b842ad9)

## Single-request latency

Use the [Qwen2.5-7B tokenizer](https://huggingface.co/Qwen/Qwen2.5-7B/resolve/d149729398750b98c0af14eb82c78cfe92750796/tokenizer.json) and the [public Chinese corpus](https://huggingface.co/datasets/huggingface/tokbench-corpora/resolve/bafa2fb4795b3bff1ae0c883c9abcb016fdc5964/fixtures/chinese.txt). The runner slices the corpus into nonoverlapping documents of up to 1 MiB at UTF-8 boundaries. It rotates the warm-up document and times each other document in a separate call to `Tokenizer::encode`. It compares each output to the model's serial token IDs outside the timed region.

Copy `long_request.rs` to `tokenizers/tk-serialize/examples/` in each checkout. From the Rust workspace inside each checkout, build and run with Rust 1.100.1.

```sh
export CARGO_TARGET_DIR="$PWD/target"
cargo build --locked --release -p tk-serialize \
  --features bpe,normalizers,parallelism,fancy-regex --example long_request
"$CARGO_TARGET_DIR/release/examples/long_request" \
  tokenizer.json chinese.txt 1048576 65536 16 0
```

The last three arguments specify slots per scratch cache, the maximum threads per encode, and the round number. Build the capacity sweep with the cache-configuration branch and run `python run_capacity.py BINARY tokenizer.json chinese.txt capacity.jsonl`. The runner verifies the loaded capacity and interleaves 1024, 8192, and 65536 slots at a thread cap of 16. For the thread sweep, compare caps of 1, 8, and 16 at 65536 slots. The cap sets the maximum parallelism available to the scheduler. The actual parallelism depends on the work planned for the input. Keep CPU affinity and NUMA placement fixed within each host.

## Standard throughput

Use [tokbench `76d9f254`](https://github.com/huggingface/tokbench/commit/76d9f254678d52fb7bd8765b7a3af9eb4b91699e) with its pipeline dependencies repinned to Tokenizers `5bd5a429`. The adapter also needs the current thread-limit, decode-options, and encoding-ID APIs. For the SplitMix64 A/B, point the candidate adapter at the patched local Tokenizers crates and use the same dependency versions and build flags in both binaries.

Place the public corpora in `data/fixtures` and the tokenizer files at `data/models/<name>/tokenizer.json`. Alongside Qwen and Chinese, use [GPT-2](https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json) and [English](https://huggingface.co/datasets/huggingface/tokbench-corpora/resolve/bafa2fb4795b3bff1ae0c883c9abcb016fdc5964/fixtures/english.txt).

```sh
tokbench measure encode --engine pipeline --engine hf-tokenizers \
  --model gpt2 --model qwen25 --corpus chinese --corpus english \
  --reps 5 --no-decode --no-memory --out results.json
```

Compare the pipeline output hashes before comparing its throughput. Preserve the raw output and record the CPU, OS, compiler, dependency lockfile, model and corpus revisions, and the exact build and run commands.

## First results

Both hosts ran openEuler 24.03 with Linux 6.6.0 and Rust 1.100.1. The single-document case used five Chinese documents of 260,857–277,024 tokens, eight randomized rounds, and 32 timed requests per configuration on each host. The timed API checked IDs against the serial path for every request. Output hashes also matched between builds and hosts. The Arm test ran in a protected window and observed no protected-container exits, restarts, or OOM events.

| Single-document variant | EPYC 9654 P50 | Kunpeng 950 P50 |
| --- | ---: | ---: |
| Main, 64K slots, 1-thread cap | 33.835 ms | 40.298 ms |
| Main, 64K slots, 8-thread cap | 33.681 ms | 40.155 ms |
| Main, 64K slots, 16-thread cap | 33.888 ms | 40.387 ms |
| SplitMix64, 64K slots, 16-thread cap | 34.057 ms | 40.044 ms |

The current scheduler plans work around special-token boundaries. A long ordinary segment can remain one task, consistent with the near-flat thread-cap sweep. The earlier RC5 benchmark ran pre-token shards concurrently. [Upstream scheduling code](https://github.com/huggingface/tokenizers/blob/5bd5a4299a1da933ea37afd3920e2d987b842ad9/tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs)

The pinned Tokenizers loader silently ignores `model.cache_capacity`, so the first sweep ran the default capacity in every row. The aggregation script excludes every such row labelled 1K or 8K. The verification run reads back the loaded BPE configuration before timing, and the patched tokbench adapter rejects a mismatch.

### Verified capacity sweep

The loader experiment is local commit `a5711335`. It passed two reader and writer tests for nondefault capacities and preserves the default when the field is absent. The [issue draft](issue-cache-capacity.md) describes the observed behavior on main.

The single-document sweep used eight interleaved rounds and 32 timed requests per capacity per host. The native batch sweep used the first 1 MiB of the same corpus, cut at a UTF-8 boundary, with three interleaved rounds and two tokbench repetitions per case. The native batch outputs matched the reference IDs. The heap disclosures are retained live heap after encoding a batch with 16 threads, measured by the tokbench memory command.

| Slots per scratch | EPYC single P50 | Kunpeng single P50 | EPYC batch MB/s | Kunpeng batch MB/s | EPYC heap MiB | Kunpeng heap MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 34.186 ms | 40.909 ms | 256.73 | 216.09 | 45.39 | 45.37 |
| 8K | 34.276 ms | 41.146 ms | 267.44 | 210.25 | 16.37 | 16.51 |
| 1K | 34.235 ms | 41.303 ms | 268.74 | 213.74 | 12.78 | 12.84 |

The 64K to 1K single-request paired latency changes were −0.17% on EPYC (95% interval −0.34% to +0.23%) and +0.88% on Kunpeng (−0.20% to +3.86%). The 16-thread batch paired throughput changes were +4.61% and −1.09%, respectively, over three rounds. The reported heap fell by about 32.5 MiB on both hosts. The current matrix covers one BPE model and one public Chinese workload.

The corrected tokbench build used the capacity experiment and a read-back check for every requested capacity. For the batch matrix, set `--cache-capacity` to each size, keep placement fixed, and vary case order between rounds.

```sh
tokbench measure scaling --engine pipeline --engine hf-tokenizers \
  --model qwen25 --corpus chinese-1m --padding off --scaling-mode native-threads \
  --max-threads 16 --cache-capacity 1024 --reps 2 --out scaling.json
tokbench measure memory --engine pipeline --model qwen25 --corpus chinese-1m \
  --threads 16 --scaling-mode native-threads --cache-capacity 1024 --reps 2 --out heap.json
```

The Arm watchdog discarded one batch attempt after the tokbench process aborted. A retry completed the case. There were no protected-container exit, restart, or OOM events during the verified runs.

The SplitMix64 patch passed 44 BPE tests. The standard tokbench encode run on EPYC 9654 used one pinned CPU, eight interleaved rounds, and five repetitions per case per round. The pipeline matched the reference and the ID hashes matched across builds in all four cells.

| Tokbench encode | Baseline MB/s | SplitMix64 MB/s | Paired throughput change (95% interval) |
| --- | ---: | ---: | ---: |
| GPT-2, Chinese | 58.89 | 60.54 | +2.42% (+0.28% to +5.15%) |
| GPT-2, English | 185.09 | 186.10 | +0.99% (+0.32% to +1.46%) |
| Qwen2.5, Chinese | 29.12 | 29.44 | +1.20% (+0.29% to +1.94%) |
| Qwen2.5, English | 132.15 | 131.43 | −0.49% (−2.23% to +1.30%) |

On the long-document case, paired SplitMix64 latency changed by +0.57% on EPYC 9654 and −1.07% on Kunpeng. The measured effect varies by workload. The patch's main property is that it preserves distinct packed pair keys before building the perfect hash.

The raw 64K latency and thread-cap runs are in the `*-long-matrix.jsonl` files. Verified capacity runs are in `*-capacity-applied.jsonl` and `*-batch-applied.tar.gz`. The original SplitMix64 tokbench runs are in `x86-tokbench-encode.tar.gz`. Run `python summarize.py` to reproduce `summary.json`. Files with `invalid-capacity` in the name retain the initial results for debugging.
