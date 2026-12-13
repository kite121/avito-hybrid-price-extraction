# Price extraction on dev300  /  300 dialogues

| Configuration | Macro-F1, % | Tokens | Cost (RUB) | P95 (s) |
|---|---:|---:|---:|---:|
| Qwen4 35B · think | 94.43 | 278483 | 1.120 | 4.35 |
| Qwen 3.7 Flash · think | 93.75 | 505464 | 4.470 | 18.23 |
| Qwen 3.7 Flash · off | 93.01 | 247908 | 0.847 | 1.51 |
| Qwen 3.8 Flash | 92.23 | 250613 | 4.211 | 9.29 |
| GLM 5.3 Flash | 91.69 | 257396 | 4.859 | 4.56 |
| DeepSeek Flash | 90.82 | 273233 | 0.658 | 1.33 |
| Qwen4 35B · off | 90.15 | 251843 | 0.710 | 1.25 |
| Gemma 26B | 89.20 | 271899 | 1.008 | 1.22 |
| Qwen 3.5 Flash | 88.50 | 250500 | 1.843 | 3.31 |

| Model | Prompt | Output cap | no_reasoning | Requests | Mean (s) |
|---|---|---:|---|---:|---:|
| Qwen4 35B · think | v01.md | 1024 | False | 303 | 1.97 |
| Qwen 3.7 Flash · think | v01.md | 4096 | False | 302 | 9.95 |
| Qwen 3.7 Flash · off | v01.md | 256 | True | 303 | 1.07 |
| Qwen 3.8 Flash | v01.md | 256 | True | 301 | 3.56 |
| GLM 5.3 Flash | v01.md | 256 | True | 303 | 2.52 |
| DeepSeek Flash | v01.md | 256 | True | 301 | 0.93 |
| Qwen4 35B · off | v01.md | 256 | True | 302 | 1.03 |
| Gemma 26B | v01.md | 256 | True | 304 | 0.86 |
| Qwen 3.5 Flash | v01.md | 256 | True | 305 | 1.54 |

Qwen 3.7 Flash with reasoning disabled and the lower cap traded 0.75 pp for a reduction in P95 from 18.23 s to 1.51 s. DeepSeek was cheaper but 2.18 pp behind. Qwen4 35B with reasoning was 1.42 pp ahead with 4.35 s P95.

On 3,621 Validation dialogues standalone fast Qwen 3.7 Flash scored 82.23% versus 85.82% for Qwen4 35B with reasoning. Local voting scored 87.59% at 13.41 RUB. A guarded cascade with local NONE and Flash first matched that result at 9.52 RUB.

The aggregate CSV contains 74 configurations, including extraction, prompting and cascade variants. These estimates concern their original input conditions. [Research guide](../../../docs/llm_research/README.md).

Historical pipeline totals include recorded retries. Missing values are unavailable. Shared calls must not be added across runs.
