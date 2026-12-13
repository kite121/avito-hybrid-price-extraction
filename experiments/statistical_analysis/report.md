# Paired comparisons for Hybrid 20%

F00 is Optimized Classical ML. F01 takes all valid reviewer corrections. F02 is the Final Hybrid Pipeline with A04. Both use the same top 20% of R08 scores and P01.

Each draw preserves conversation groups and vertical composition. We used 10,000 paired bootstrap draws for pointwise 95% intervals and 10,000 two-sided paired group swaps for Macro-F1 (seed 42). Exact McNemar tests use changes in correctness including NONE. Holm adjustment covers all eight available comparisons separately for each test type. This is an exploratory summary of the retained comparisons after model selection.

| Split | Comparison | Δ pp | 95% CI | Fixed | Harmed | Permutation p | Holm p | McNemar Holm p |
|---|---|---:|---|---:|---:|---:|---:|---:|
| validation | Classical ML Baseline → F00 | +2.248 | [-0.383, +5.004] | 67 | 40 | 0.10219 | 0.40876 | 0.05280 |
| validation | F00 → F01 | +0.478 | [-2.411, +3.353] | 73 | 57 | 0.74803 | 0.74803 | 0.29923 |
| validation | F01 → F02 | +1.033 | [-0.071, +2.401] | 20 | 11 | 0.10269 | 0.40876 | 0.29923 |
| validation | F00 → F02 | +1.511 | [-1.028, +4.077] | 62 | 37 | 0.25757 | 0.51515 | 0.05280 |
| validation | Classical ML Baseline → F02 | +3.758 | [+0.765, +6.859] | 93 | 41 | 0.01550 | 0.09299 | 4.94e-05 |
| train_oof | F00 → F01 | +1.039 | [+0.133, +1.971] | 445 | 371 | 0.02880 | 0.14399 | 0.05280 |
| train_oof | F01 → F02 | +1.637 | [+1.075, +2.209] | 175 | 80 | 1.00e-04 | 0.00080 | 1.82e-08 |
| train_oof | F00 → F02 | +2.677 | [+1.942, +3.433] | 365 | 196 | 1.00e-04 | 0.00080 | 7.11e-12 |

The historical baseline has no matching Train OOF predictions. Train uses all grouped out-of-fold predictions, including the reviewer pilot. Stage 5 reports a different subset that excludes pilot groups. Validation informed policy selection. These intervals condition on the saved predictions and do not account for that selection or for retraining and provider variability.

[Aggregate results](../../data/statistical_analysis/results.csv)

![Paired differences](results.png)
