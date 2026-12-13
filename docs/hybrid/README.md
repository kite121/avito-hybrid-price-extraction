# Hybrid decisions

**Current release.** [F02](../../artifacts/hybrid/final/config.json) uses R08, P01 for every vertical, the original Stage 5 A04 and a 20% quota.

## Routing and oracle

The [R08 router](../../experiments/hybrid/confidence_router/report.md) learns whether the OOF quote disagrees with the target. At inference it sees scores, candidate competition, gaps, decision type and vertical. The error labels and mined causes stay out of its inputs. Selection gives equal weight to Train error F1 at a fitted cutoff and mean recall at four quotas. At 20% on Validation, R08 found 141 of 155 errors. Random selection found 31. The [oracle](../../experiments/hybrid/oracle_simulation/report.md) at the same quota would score 99.17%, assuming every reviewed answer becomes correct.

## Reviewer and acceptance

All variants used Qwen 3.7 Flash on RouterAI with temperature zero, 48 output tokens, JSON mode and reasoning off. L01 sees the dialogue, L02 adds candidates and L03 also sees the original prediction. The [reviewer comparison](../../experiments/hybrid/llm_reviewer/report.md) expanded a seeded sample from 300 to 1,500 of the 3,835 routed Train chats. L01 led initially. L03 won on the larger sample, correcting 165 errors and harming 152 valid predictions. Invalid outputs preserve ML.

The [acceptance comparison](../../experiments/hybrid/correction_acceptance/report.md) uses only changed, valid quotes to train the filter. All unchanged rows retain ML during evaluation. Nested grouped folds exclude reviewer selection groups from tuning and evaluation. The original filter used depth 2 CatBoost, 180 iterations and a 0.352514 cutoff. It prevented 20 harmful edits while losing 11 fixes on Validation.

## Shared instruction

[Prompt research](../../experiments/hybrid/prompt_optimization/report.md) compared three instructions on a separate group-disjoint sample of 1,000 routed Train rows. P01 achieved the highest Macro-F1 and is applied across all four verticals. The [final comparison](../../experiments/hybrid/final_optimization/report.md) measures the value of the gate with the routing quota held constant.
