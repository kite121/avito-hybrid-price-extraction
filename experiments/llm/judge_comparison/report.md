# Second opinion on Qwen4 35B  /  pilot50 and dev300

| Configuration | Macro-F1 change (pp) | Fixed | Harmed | Extra cost (RUB) |
|---|---:|---:|---:|---:|
| claude-haiku-5.5 | -10.93 | 1 | 5 | — |
| deepseek-flash | -1.89 | 1 | 2 | — |
| gemma-4-26b | +2.62 | 2 | 1 | — |
| glm-5.3-flash | -1.89 | 1 | 2 | — |
| qwen-35b | +0.00 | 1 | 1 | — |
| Gemma v01_pilot | -3.94 | 0 | 2 | 0.207 |
| Gemma v02_dev | +0.42 | 3 | 1 | 0.812 |
| Gemma v02_pilot | -1.67 | 0 | 1 | 0.137 |
| Gemma v03_pilot | -4.77 | 0 | 3 | 0.107 |

| Judge | Sample | Before (%) | After (%) | Extra tokens | Chain cost (RUB) |
|---|---|---:|---:|---:|---:|
| claude-haiku-5.5 | pilot50 | 95.45 | 84.52 | 92326 | — |
| deepseek-flash | pilot50 | 95.45 | 93.56 | 95200 | — |
| gemma-4-26b | pilot50 | 95.45 | 98.08 | 63581 | — |
| glm-5.3-flash | pilot50 | 95.45 | 93.56 | 82608 | — |
| qwen-35b | pilot50 | 95.45 | 95.45 | 72950 | — |
| Gemma v01_pilot | pilot50 | 98.08 | 94.14 | 55870 | 0.325 |
| Gemma v02_dev | dev300 | 90.15 | 90.56 | 218487 | 1.522 |
| Gemma v02_pilot | pilot50 | 98.08 | 96.41 | 36764 | 0.255 |
| Gemma v03_pilot | pilot50 | 98.08 | 93.30 | 28442 | 0.226 |

The first five rows share an original pilot of 50 examples. Gemma 26B gained two fixes and introduced one error. On the faster primary configuration, all three Gemma prompts lost quality on pilot50. On dev300, v02 gained 0.42 pp for 218,487 extra tokens and 0.812 RUB. The final pipeline omits this stage.

Historical pipeline totals include recorded retries. Missing values are unavailable. Shared calls must not be added across runs.
