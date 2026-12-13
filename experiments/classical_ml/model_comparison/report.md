# Validation comparison

| Model | Goods | Transport | Realty | Services | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Previous Classical ML | 93.930 | 92.558 | 84.639 | 72.381 | 85.877 |
| Two general rankers | 91.601 | 92.485 | 85.266 | 74.227 | 85.895 |
| Short Goods context and trade ranker | 92.994 | 93.378 | 85.266 | 74.227 | 86.466 |
| Seller response and confirmation | 93.720 | 93.746 | 85.266 | 74.227 | 86.740 |

All values are percentages. Exact-match F1 is twice the number of correct non-NONE quotes divided by the combined number of predicted and labeled prices per vertical. Macro-F1 is the unweighted mean. No reviewer calls contributed to these scores.

A buyer can first offer one amount and later raise it. Another dialogue might contain the same two amounts with the higher one coming from the seller. The new branch encodes the speaker, the response and price ratios. In Goods the confirmation step reduces false alarms but can reject true offers. The model found 291 of 315 prices with 306 guesses in Goods, versus 294 with 311 guesses previously. Transport improved from 684 to 697 exact matches.

Grouped Train OOF Macro-F1 went from 82.833% to 84.294%. These folds informed thresholds, and Validation was checked repeatedly to compare architectures. Neither is an untouched test of generalization.

Run `python experiments/classical_ml/model_comparison/compare.py` from the root to reproduce the paired comparison and chart from aggregate joint counts. Each bin records vertical, target presence, previous price presence and hit, new price presence and hit, and its frequency. No group repeated in Validation. With 20,000 stratified paired bootstrap samples and 20,000 paired swaps, seed 42, the difference was +0.863 percentage points, 95% interval [−1.908, +3.605], two-sided p=0.5414. This does not establish superiority or non-inferiority.

![Previous and current validation results](results.png)
