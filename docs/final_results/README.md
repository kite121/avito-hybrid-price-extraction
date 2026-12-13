# Final · Hybrid 20%

F02 uses a 20% quota and the original P01 reviewer with the Stage 5 acceptance model. Its Validation Macro-F1 is 88.250%. Test includes 669 reviews, 138 accepted corrections, 375,308 input tokens and 4,886 output tokens. Equivalent inference cost is 1.280 RUB. Training reviews cost about 7.389 RUB before reuse.

The A04 CatBoost filter accepts a proposed correction at a score of 0.35251436486402854 or higher. All other predictions remain unchanged. The final Test CSV contains 1,261 prices and 2,088 NONE values. The test set has no public labels.

![Validation scores](../../artifacts/hybrid/final/results.png)

![F1 by vertical](../../experiments/hybrid/final_optimization/results.png)

[Quality and cost](../../experiments/hybrid/final_optimization/report.md) · [Statistical tests](../statistical_analysis/README.md)
