# Selecting a reviewer

These historical experiments use smaller samples and different prompts from the routed evaluation. They were reconstructed from aggregate records. No extra inference was performed for the historical comparisons.

On dev300, Qwen 3.7 Flash with reasoning off scored 93.01% using 247,908 tokens and 0.847 RUB with p95 of 1.51 s. With reasoning on, it reached 93.75% using 505,464 tokens and 4.470 RUB with p95 of 18.23 s. Qwen4 35B reached 94.43% at 1.120 RUB. DeepSeek Flash was cheaper at 0.658 RUB with 90.82%. The fast, reasoning-free Qwen configuration was fixed before the hybrid research.

The Gemma 26B second pass with v02 on dev300 fixed three cases and harmed one, gaining 0.42 pp for 0.812 RUB extra. The gain varied across smaller runs. On pilot50 the rule selector reduced cost for Qwen 3.7 at equal F1, but hurt the 35B model. Adding Ministral 3B to the latter raised combined tokens from 41,852 to 48,935 and cost from 0.119 to 0.213 RUB. The final reviewer receives full context with no separate judge or selector.

[Model comparison](../../experiments/llm/model_comparison/report.md) · [Judge](../../experiments/llm/judge_comparison/report.md) · [Context](../../experiments/llm/context_optimization/report.md)
