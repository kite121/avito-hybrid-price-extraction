# Reviewer selection

R08 routes the highest-risk 20%. The initial random sample of 300 (seed 42) was extended by 1,200 from the remaining rows (seed 4201), without looking at labels. L01 receives the conversation, L02 adds candidates, L03 adds the ML prediction too. We select **L03** by the change on the entire Train OOF when replacing only the 1,500 sampled predictions. The first two blocks show sensitivity to sample size. They are disjoint. The third block pools them.

| Rows | Input | ML | Reviewer | Full Train Δ (pp) | Fixed | Harmed |
|---|---|---:|---:|---:|---:|---:|
| 300 | L01 | 73.82% | 76.64% | +0.066 | 41 | 37 |
| 300 | L02 | 73.82% | 75.69% | -0.046 | 39 | 37 |
| 300 | L03 | 73.82% | 76.11% | +0.019 | 33 | 28 |
| 1200 | L01 | 75.42% | 73.00% | -0.476 | 160 | 185 |
| 1200 | L02 | 75.42% | 75.27% | -0.208 | 157 | 180 |
| 1200 | L03 | 75.42% | 76.47% | +0.016 | 132 | 124 |
| 1500 | L01 | 75.13% | 73.76% | -0.408 | 201 | 222 |
| 1500 | L02 | 75.13% | 75.45% | -0.248 | 196 | 217 |
| 1500 | L03 | 75.13% | 76.44% | +0.035 | 165 | 152 |

The early ranking reversed on expansion. A larger number of fixes can coincide with a loss when the reviewer also introduces more false prices. The Stepik metric weights verticals equally and excludes correct NONE from the numerator. The full Train figures below include the selection sample. Only the winner was evaluated on Validation.

| Sample | ML | Reviewer | Δ, pp | Oracle | Oracle gain captured | Fixed | Harmed | Still Wrong | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L01 · 1500 | 75.13% | 73.76% | -1.37 | 100.00% | -5.5% | 201 | 222 | 181 | 26 (1.73%) |
| L02 · 1500 | 75.13% | 75.45% | +0.32 | 100.00% | 1.3% | 196 | 217 | 186 | 5 (0.33%) |
| L03 · 1500 | 75.13% | 76.44% | +1.31 | 100.00% | 5.3% | 165 | 152 | 217 | 5 (0.33%) |
| train_oof | 84.29% | 85.33% | +1.04 | 98.66% | 7.2% | 445 | 371 | 543 | 18 (0.47%) |
| validation | 86.74% | 87.22% | +0.48 | 99.17% | 3.8% | 73 | 57 | 68 | 2 (0.28%) |

## F1 by vertical

| Sample | Goods | Transport | Realty | Services |
|---|---:|---:|---:|---:|
| 1500 · ML | 77.98% | 75.60% | 75.56% | 71.39% |
| 1500 · L01 | 77.85% | 72.67% | 76.26% | 68.25% |
| 1500 · L02 | 78.95% | 79.49% | 75.18% | 68.18% |
| 1500 · L03 | 81.67% | 77.86% | 76.76% | 69.50% |
| train_oof · ML | 91.43% | 92.73% | 85.61% | 67.40% |
| train_oof · Reviewer | 92.12% | 92.76% | 86.16% | 70.29% |
| train_oof · Oracle | 99.16% | 99.34% | 98.93% | 97.23% |
| validation · ML | 93.72% | 93.75% | 85.27% | 74.23% |
| validation · Reviewer | 93.58% | 94.06% | 88.15% | 73.08% |
| validation · Oracle | 99.84% | 99.00% | 100.00% | 97.83% |

## Usage

| Sample | Rows | Input | Output | ₽ | ₽ / chat | Mean, s | P95, s | Total, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L01 · 1500 | 1500 | 753951 | 11284 | 2.5924 | 0.001728 | 1.085 | 1.505 | 1626.8 |
| L02 · 1500 | 1500 | 801552 | 11311 | 2.7464 | 0.001831 | 1.083 | 1.418 | 1624.0 |
| L03 · 1500 | 1500 | 846522 | 11183 | 2.8899 | 0.001927 | 0.994 | 1.573 | 1490.7 |
| train_oof | 3835 | 2166039 | 28202 | 7.3886 | 0.001927 | 0.999 | 1.620 | 3832.6 |
| validation | 724 | 406855 | 5305 | 1.3879 | 0.001917 | 0.959 | 1.438 | 694.6 |

Costs include reused responses at original prices. This run spent 8.7582 RUB for 4980 new calls, including the additional L01 Train rows already processed when the design changed. Those extra rows are excluded from the three-way comparison. Invalid quotes keep ML. The cache matches the full model input and generation settings.

## Remaining errors among reviewed Validation rows

| Vertical | Error | Count |
|---|---|---:|
| Transport | false price | 24 |
| Transport | different quote | 24 |
| Realty | false price | 15 |
| Services | false price | 13 |
| Goods | different quote | 13 |
| Realty | different quote | 12 |
| Goods | false price | 12 |
| Services | different quote | 6 |
| Transport | missed price | 3 |
| Goods | missed price | 2 |
| Services | missed price | 1 |

A verbatim quote may still describe a seller price, a rejected amount or a fee. The next experiment tests filtering valid changes using grouped training data.

![Reviewer comparison](results.png)
