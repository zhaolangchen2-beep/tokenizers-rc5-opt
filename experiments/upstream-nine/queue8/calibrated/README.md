# Eight-slot queue on main | Hold for English batch throughput

Single-request P50 and P99 pass all nine cases on both hosts. Batch throughput
passes seven of nine on each host. One loss exceeds the measured noise bound
across its entire 95% interval. Three more exceed the bound at the point
estimate only. Keep the candidate out of the performance PR until resolved.

[Acceptance rules](../../README.md#performance-pr-acceptance) |
[Patch, tokbench throughput and host details](../README.md) |
[English and RC5 diagnosis](../diagnosis/README.md)

Each entry gives **improvement / allowed loss** in percent. Positive is faster.
Lengths are input bytes. Single-request latency uses one CPU and 12 balanced
blocks. Batch uses four documents on four cores and pools the original 12
blocks with 12 confirmation blocks. The control uses separate launches of the
same baseline binary. It measures run noise for these inputs, excluding
rebuild variation. Long-input P99 has only 18 samples per block and is close
to the maximum. These Rust runs do not measure vLLM serving throughput.

## EPYC 9654

[Manifest](x86_64/meta.json) | [First run](x86_64/triples.jsonl) | [Batch confirmation](x86_64/repeat.jsonl)

| Input | P50 | P99 | Batch throughput | Decision |
|---|---:|---:|---:|---|
| chinese-512 | +3.779% / 0.541% | +1.244% / 1.768% | +0.012% / 0.108% | pass |
| chinese-16384 | +3.971% / 0.259% | +3.393% / 0.845% | +0.164% / 0.692% | pass |
| chinese-262144 | +3.684% / 0.230% | +3.211% / 0.320% | +0.264% / 0.724% | pass |
| english-512 | +1.049% / 1.326% | +1.635% / 4.127% | -0.622% / 0.584% | repeat |
| english-16384 | +0.482% / 1.165% | +0.034% / 0.750% | -1.125% / 0.402% | repeat |
| english-262144 | +0.520% / 0.880% | +0.256% / 0.595% | -0.480% / 0.992% | pass |
| mixed-512 | +2.919% / 0.664% | +2.198% / 1.807% | -0.217% / 0.409% | pass |
| mixed-16384 | +3.335% / 0.285% | +1.863% / 0.811% | -0.398% / 0.540% | pass |
| mixed-262144 | +3.630% / 0.427% | +3.104% / 0.511% | -0.200% / 0.406% | pass |

Batch exceptions with paired 95% intervals in percent

- english-512 -0.622% noise 0.584% CI [-0.869, +0.366] repeat
- english-16384 -1.125% noise 0.402% CI [-1.515, -0.186] repeat

## Kunpeng 950

[Manifest](aarch64/meta.json) | [First run](aarch64/triples.jsonl) | [Batch confirmation](aarch64/repeat.jsonl)

| Input | P50 | P99 | Batch throughput | Decision |
|---|---:|---:|---:|---|
| chinese-512 | +3.853% / 0.369% | +1.742% / 2.995% | +3.720% / 0.394% | pass |
| chinese-16384 | +3.848% / 0.101% | +3.349% / 0.993% | +3.148% / 0.352% | pass |
| chinese-262144 | +4.781% / 0.229% | +4.587% / 0.253% | +3.558% / 0.750% | pass |
| english-512 | +0.930% / 0.351% | +1.773% / 2.128% | -1.121% / 0.419% | regression |
| english-16384 | +0.622% / 0.497% | +0.580% / 1.114% | -0.761% / 0.430% | repeat |
| english-262144 | -0.500% / 0.679% | +0.399% / 0.640% | -0.318% / 0.686% | pass |
| mixed-512 | +3.181% / 0.507% | +1.469% / 1.057% | +2.656% / 0.456% | pass |
| mixed-16384 | +3.407% / 0.430% | +3.204% / 1.369% | +1.927% / 0.581% | pass |
| mixed-262144 | +3.490% / 0.478% | +3.663% / 0.638% | +3.220% / 0.607% | pass |

Batch exceptions with paired 95% intervals in percent

- english-512 -1.121% noise 0.419% CI [-1.651, -0.623] regression
- english-16384 -0.761% noise 0.430% CI [-1.688, -0.347] repeat

Run `python -B queue8/audit.py` from the upstream-nine directory to check
binary and token hashes and reproduce the decisions. Exit code 1 after the
ID cross-check indicates the performance hold. Retain both runs when auditing.
