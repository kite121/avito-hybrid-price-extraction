# Choosing reviewer instructions

R08 routed 3,835 chats. We drew 1,000 (seed 62026) after excluding the Stage 4 sample, individually discussed examples and their groups. P01 reproduces L03. P02 clarifies who proposes the price. P03 adds five synthetic examples. All runs use Qwen 3.7 Flash, no reasoning, temperature zero, 48 output tokens, the chat, candidate quotes and the ML prediction.

| Prompt | Macro, % | Goods | Transport | Realty | Services | Fixed | Harmed | Full Train Δ, pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ML | 75.51 | 78.37 | 83.19 | 77.34 | 63.16 | 0 | 0 | 0 |
| P01 | 77.79 | 81.87 | 79.18 | 80.94 | 69.17 | 115 | 93 | +0.444 |
| P02 | 77.77 | 82.78 | 79.49 | 81.25 | 67.58 | 128 | 94 | +0.418 |
| P03 | 77.11 | 82.28 | 78.84 | 81.31 | 66.00 | 122 | 93 | +0.346 |

| Prompt | Input | Output | ₽ | Total s | Mean s | P95 s | Invalid, % |
|---|---:|---:|---:|---:|---:|---:|---:|
| P01 | 559176 | 7305 | 1.9078 | 1004.3 | 1.004 | 1.666 | 0.50 |
| P02 | 546176 | 6933 | 1.8606 | 1052.9 | 1.053 | 1.371 | 0.40 |
| P03 | 675176 | 6692 | 2.2737 | 1052.8 | 1.053 | 1.348 | 0.20 |

**P01** leads by sample Macro-F1. Costs and latency include original cached calls. Invalid answers preserve ML.

![Prompt comparison](results.png)
