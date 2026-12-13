# Stage 5. Correction acceptance

Nested grouped cross-validation selected **A04** at 88.252% on eligible Train rows. A single operating threshold and model parameters were then selected on pooled OOF scores. The decision to retain a filter requires a gain over both simple policies on Validation. The resulting policy is **A04**.

## Train OOF excluding pilot groups

| Policy | Macro-F1 | Δ ML, pp | Δ A01, pp | Fixed | Harmed | Accepted | Acceptance Rate | Correction Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A00 · Keep ML | 85.609% | +0.000 | -1.491 | 0 | 0 | 0 | 0.00% | — |
| A01 · Always Accept | 87.100% | +1.491 | +0.000 | 280 | 219 | 579 | 100.00% | 48.36% |
| A02 · Rules | 87.335% | +1.726 | +0.235 | 247 | 152 | 467 | 80.66% | 52.89% |
| A03 · Logistic Regression | 87.600% | +1.992 | +0.501 | 222 | 125 | 394 | 68.05% | 56.35% |
| A04 · CatBoost | 88.252% | +2.644 | +1.153 | 233 | 120 | 398 | 68.74% | 58.54% |

### F1 by vertical

| Policy | Goods | Transport | Realty | Services |
|---|---:|---:|---:|---:|
| A00 | 93.847% | 94.857% | 88.270% | 65.460% |
| A01 | 94.106% | 94.774% | 88.715% | 70.804% |
| A02 | 94.572% | 95.050% | 89.163% | 70.554% |
| A03 | 94.653% | 95.246% | 89.744% | 70.760% |
| A04 | 94.784% | 95.270% | 90.039% | 72.917% |

## Full Validation

| Policy | Macro-F1 | Δ ML, pp | Δ A01, pp | Fixed | Harmed | Accepted | Acceptance Rate | Correction Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A00 · Keep ML | 86.740% | +0.000 | -0.478 | 0 | 0 | 0 | 0.00% | — |
| A01 · Always Accept | 87.217% | +0.478 | +0.000 | 73 | 57 | 144 | 100.00% | 50.69% |
| A04 · CatBoost | 88.250% | +1.511 | +1.033 | 62 | 37 | 109 | 75.69% | 56.88% |

### F1 by vertical

| Policy | Goods | Transport | Realty | Services |
|---|---:|---:|---:|---:|
| A00 | 93.720% | 93.746% | 85.266% | 74.227% |
| A01 | 93.584% | 94.063% | 88.146% | 73.077% |
| A04 | 93.228% | 94.758% | 88.545% | 76.471% |

The selected candidate accepted 109 of 144 changes. It prevented 20 harmful edits and missed 11 successful changes relative to accepting every valid correction. The change in macro-F1 was +1.033 percentage points.

## Threshold search

| Method | Parameters | Cutoff | Pooled Train F1 |
|---|---|---:|---:|
| A02 | Fixed weights | 0.43437403 | 87.560% |
| A03 | C=0.03, class_weight=balanced, l1_ratio=1.0 | 0.46507384 | 88.363% |
| A04 | rsm=0.65, random_strength=2.0, learning_rate=0.025, l2_leaf_reg=12, iterations=180, depth=2 | 0.35251436 | 88.423% |

Thirty-six logistic settings and 36 sampled CatBoost settings were evaluated. The objective uses exact quote counts over all eligible dialogues, retaining the original prediction for all unchanged rows. Pilot groups are excluded from evaluation and tuning. The final fit includes all changed training rows.

## Feature weights

CatBoost PredictionValuesChange in percent. Correlated features may share importance.

| Feature | Weight |
|---|---:|
| `llm_length` | 13.9611 |
| `length_change` | 13.1214 |
| `llm_log_amount` | 7.3154 |
| `chat_support` | 5.1459 |
| `llm_rank` | 4.8980 |
| `llm_gbm` | 4.5965 |
| `llm_position` | 4.5483 |
| `llm_raw` | 3.2697 |
| `chat_probability` | 2.9014 |
| `amount_diff_relative` | 2.7704 |
| `router_score` | 2.7311 |
| `llm_score_gap` | 2.5586 |

![Results](results.png)
