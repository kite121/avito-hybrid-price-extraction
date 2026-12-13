# Optimized Classical ML

The training recipe reconstructs three historical holdouts (50, 300 and 300 chats) and removes overlapping and near-identical examples against the reserved data and Validation. The remaining 19,177 chats are grouped by identifier and matching conversation content. Four stratified grouped folds provide held-out predictions. Training excludes close matches to each held fold.

1. [Candidates](../../src/classical_ml/candidates.py) track possible buyer amounts and their literal spans. Normalization supports comparisons while output remains verbatim.
2. [Features](../../src/classical_ml/features.py) represent speaker context, nearby words, units and quote shape. [Turn evidence](../../src/classical_ml/ranker.py) and [trade features](../../src/classical_ml/features.py) capture responses and competing bids.
3. [Ranking](../../src/classical_ml/ranker.py) combines sparse linear predictions, a chat-level offer estimate and LightGBM. The stack builds held-out linear evidence for tree fitting. A second context window and a specialist for Goods and Transport supplement the main branches.
4. [Decision logic](../../src/classical_ml/decision.py) aggregates duplicate quote texts and applies thresholds by vertical. A separate CatBoost check confirms Goods proposals. Candidate scores precede this final confirmation.

The two general rankers reached 85.895% Validation Macro-F1. Shorter Goods context and the trade branch reached 86.466%. Seller response and confirmation reached 86.740%. The preceding classical solution scored 85.877%. The new model improved three verticals but lost 0.21 pp on Goods. The historical benchmark used in S01 is a separate 84.492% result.

Among 1,095 OOF errors, 392 were false prices, 377 missed offers, 209 wrong prices and 117 wrong boundaries. For 703 errors with a labeled price, 91 lacked the exact candidate. The reviewer can supply a missing quote and the gate can reject an unsupported change.

[Model comparison](../../experiments/classical_ml/model_comparison/report.md) · [Error analysis](../../experiments/classical_ml/error_analysis/report.md) · [Frozen parameters](../../artifacts/classical_ml/config.json)
