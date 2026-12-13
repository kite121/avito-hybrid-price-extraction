# End-to-end context selection  /  pilot50, 50 dialogues

| Configuration | Macro-F1, % | Tokens | Cost (RUB) | P95 (s) |
|---|---:|---:|---:|---:|
| 3.7 · full | 97.73 | 84750 | 0.752 | 22.58 |
| 3.7 · rules | 97.73 | 75849 | 0.676 | 17.94 |
| 35B · full | 98.08 | 41852 | 0.119 | 2.13 |
| 35B · rules | 92.31 | 37349 | 0.107 | 1.24 |
| 35B · Ministral 3B | 93.91 | 48935 | 0.213 | 1.67 |

| Configuration | Main input | Selector tokens | Requests | Mean (s) |
|---|---:|---:|---:|---:|
| 3.7 · full | 40343 | 0 | 50 | 9.53 |
| 3.7 · rules | 35829 | 0 | 50 | 8.58 |
| 35B · full | 41039 | 0 | 50 | 1.11 |
| 35B · rules | 36525 | 0 | 50 | 1.05 |
| 35B · Ministral 3B | 37585 | 10534 | 61 | 1.15 |

Rules saved 8,901 tokens with unchanged Qwen 3.7 Flash quality in the reasoning configuration. With Qwen4 35B, the same policy saved 4,503 tokens but lost 5.77 pp. Ministral kept 25 of 25 labeled quotes. The selected-input chain consumed 38,401 main tokens and 10,534 selector tokens. The final reviewer uses full context.

Separate selector-only trials are listed in the aggregate CSV. On eight examples Gemma 3 4B had two malformed answers and Ministral had none. Running Ministral alone on all 50 cost 21,673 tokens. This separate run is excluded from chain costs.

Historical pipeline totals include recorded retries. Missing values are unavailable. Shared calls must not be added across runs.
