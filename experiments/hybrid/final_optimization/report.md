# Validation at a fixed 20% quota

F00 is Optimized Classical ML. F01 takes all valid corrections from P01. F02 keeps only corrections accepted by the A04 filter. F01 and F02 use identical R08 routing. Fixed and harmed are relative to F00.

| Model | Goods | Transport | Realty | Services | Macro-F1 | Fixed | Harmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical ML Baseline | 93.269% | 92.535% | 86.164% | 66.000% | 84.492% | — | — |
| F00 | 93.720% | 93.746% | 85.266% | 74.227% | 86.740% | 0 | 0 |
| F01 | 93.584% | 94.063% | 88.146% | 73.077% | 87.217% | 73 | 57 |
| F02 | 93.228% | 94.758% | 88.545% | 76.471% | 88.250% | 62 | 37 |

The shared batch includes 724 reviews, 406,855 input tokens and 5,305 output tokens. The recorded equivalent cost was 1.3879 RUB. Summed request latency was 694.6 seconds.

F02 gained 1.511 pp over F00 and 1.033 pp over F01. Validation informed the release decision. See the [paired analysis](../../statistical_analysis/report.md) for uncertainty.

![Validation comparison](results.png)
