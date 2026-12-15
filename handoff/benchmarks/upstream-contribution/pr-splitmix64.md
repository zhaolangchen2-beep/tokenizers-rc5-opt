# Use bijective prehashing for BPE cold pairs

The cold merge map packs its two 32-bit symbol IDs into one integer and prehashes that integer before building PtrHash. Use the crate's existing `splitmix64` finalizer so distinct packed pairs stay distinct at this step. The lookup still compares the full original key because keys outside the build set can index the same slot. This also removes the map's seeded hasher state.

## Validation

- Base commit `5bd5a4299a1da933ea37afd3920e2d987b842ad9`.
- `cargo test --locked -p tk-encode --features parallelism bpe` passed 44 tests on x86_64. The pair-map tests exercise dense runs in either half of the packed integer and absent keys.
- Ran eight interleaved baseline/candidate `tokbench measure encode` rounds using release builds with identical flags. The EPYC 9654 test ran on openEuler 24.03 and pinned one CPU. All outputs matched the reference token IDs.

| Model and corpus | Paired throughput change | 95% interval |
| --- | ---: | ---: |
| GPT-2, Chinese | +2.42% | +0.28% to +5.15% |
| GPT-2, English | +0.99% | +0.32% to +1.46% |
| Qwen2.5, Chinese | +1.20% | +0.29% to +1.94% |
| Qwen2.5, English | −0.49% | −2.23% to +1.30% |

On a separate Qwen2.5 single-document test using 1 MiB Chinese slices, paired latency changed by +0.57% on EPYC 9654 and −1.07% on Kunpeng 950. The performance results vary by workload. [Reproducible workloads and commands](README.md)
