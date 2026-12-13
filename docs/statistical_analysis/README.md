# Paired evaluation of Hybrid 20%

We compared the saved predictions with 10,000 paired, group-stratified bootstrap draws and 10,000 two-sided paired permutation draws. We applied Holm adjustment across five Validation and three Train comparisons. McNemar tests use exact correctness, including NONE. They measure a different outcome from Macro-F1.

On Validation, F02 improved Macro-F1 by 1.511 pp over Optimized Classical ML. The pointwise 95% interval was [−1.028, +4.077] pp and adjusted permutation p was 0.51515. Against the 84.492% historical baseline the difference was +3.758 pp with adjusted p of 0.09299. Both adjusted p-values exceed 0.05. Model selection used Validation, so these results are exploratory.

[Methods and results](../../experiments/statistical_analysis/report.md) · [Aggregate data](../../data/statistical_analysis/results.csv)

![Paired tests](../../experiments/statistical_analysis/results.png)
