# Price extraction errors

There are 1095 mismatches in 19177 Train OOF chats (5.71%). Ranks refer to the quote list before the extra Goods confirmation.

| Type | Count | 1 | 2 | 3 | Lower | Absent |
|---|---:|---:|---:|---:|---:|---:|
| False Positive | 392 | — | — | — | — | — |
| False Negative | 377 | 267 | 60 | 11 | 10 | 29 |
| Wrong Price | 209 | 14 | 129 | 24 | 15 | 27 |
| Wrong Span | 117 | 5 | 71 | 5 | 1 | 35 |
| All with a price | 703 | 286 | 260 | 40 | 26 | 91 |

We matched 708 cases to previous human-readable reviews by conversation, prediction and label. The remaining 387 cases use context cues with spot checks. The categories describe plausible explanations. Some examples remain ambiguous.

| Context | Count |
|---|---:|
| Price clarification | 110 |
| Ambiguous context | 109 |
| Short reply | 96 |
| Other or previous price | 81 |
| Competing offers | 78 |
| Missed deal | 76 |
| Non-price number | 68 |
| Selling or buyback | 64 |
| Equivalent notation | 51 |
| Fee or discount | 49 |
| Range or alternatives | 47 |
| Implicit budget | 43 |
| Rejected or hypothetical | 40 |
| Offer labelled NONE | 37 |
| Extra or missing words | 33 |
| Final period | 25 |
| Unusual notation | 24 |
| Missing buyer quote | 19 |
| Scale omitted | 17 |
| Different items or units | 11 |
| Mixed languages | 6 |
| Order template | 5 |
| Conflicting labels | 4 |
| Revised amount | 2 |

In one Realty conversation the model treated a viewing time as an offer. Another buyer offered immediate collection but the Goods confirmation rejected the quote. Competing offers also misled the ranker. A reviewer can inspect neighboring turns and repair boundaries. Conflicting labels and missing source quotes limit recovery.

## Router signals

| Signal | Errors / chats | Rate |
|---|---:|---:|
| NONE with chat probability > 0.70 | 64 / 143 | 44.8% |
| Margin < 0.10 with first score > 0.15 | 108 / 268 | 40.3% |
| Price with chat probability < 0.30 | 125 / 373 | 33.5% |
| Candidates scoring at least 0.25 in different messages | 175 / 714 | 24.5% |
| LR and LightGBM disagreement > 0.40 | 160 / 690 | 23.2% |
| Threshold distance < 0.10 | 284 / 2551 | 11.1% |

![Results](results.png)
