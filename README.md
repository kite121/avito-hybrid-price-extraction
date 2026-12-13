# Buyer price extraction · Final

Return the highest active offer made by the buyer as an exact quote, or `NONE`. The Final Hybrid Pipeline (F02) achieves **88.250% Validation Macro-F1**. It uses R08 to select 20% of dialogues, P01 for every vertical, and A04 to filter corrections.

## Quick start

Use Python 3.13. Put the original `train.csv`, `val.csv` and `test.csv` in `data/original/`. Place the private Stepik `.env` next to `final.py` and set a dedicated RouterAI key before live execution. The template contains no credential. The default run submits selected chats to RouterAI and incurs charges.

```bash
python -m pip install -r requirements.txt
python final.py
```

The output is `answer.csv`. Use `python final.py --hybrid estimate` for a local cost estimate, or `python final.py --classical-only` for standalone ML. See [reproduction](docs/reproduction/README.md) for caching, costs and offline checks.

## Architecture

```mermaid
flowchart LR
    A[Dialogue] --> B[Optimized Classical ML]
    B --> C{R08 top 20%}
    C -->|No| D[Keep ML]
    C -->|Yes| E[Qwen 3.7 Flash]
    E --> F{Valid change and A04 accepts}
    F -->|No| D
    F -->|Yes| G[Use reviewed quote or NONE]
```

## Validation

| Policy | Macro-F1 | Goods | Transport | Realty | Services | Reviews |
|---|---:|---:|---:|---:|---:|---:|
| Classical ML Baseline | 84.492% | 93.269% | 92.535% | 86.164% | 66.000% | 0 |
| Optimized Classical ML | 86.740% | 93.720% | 93.746% | 85.266% | 74.227% | 0 |
| **F02 · frozen 20%** | 88.250% | 93.228% | 94.758% | 88.545% | 76.471% | 724 |

F02 gains 1.511 pp over Optimized Classical ML. Of 144 valid reviewer changes, A04 accepted 109. The final system fixed 62 errors and harmed 37 answers. The 724 Validation reviews used 406,855 input and 5,305 output tokens, 1.388 RUB in equivalent charges and 694.6 seconds of summed latency. Validation informed policy selection. The gain over Optimized Classical ML was not statistically significant in the paired permutation test after adjustment.

![Evolution of solution quality](artifacts/hybrid/final/results.png)

### Validation strategy

We retained 19,177 training rows for four grouped out-of-fold splits. We used Train scores to compare prompts and tune the final thresholds. The 3,621 Validation rows were inspected in earlier research, so the results are exploratory. We applied paired bootstrap and permutation tests to exact quote Macro-F1. Test contains 3,349 unlabeled rows.

### Error-driven improvement

| Observed error | Investigation | Decision |
|---|---|---|
| A viewing time was classified as a Realty price. Other errors involved down payments and amounts of discounts. | We compared independent extraction, candidate selection and review of the proposed price. | L03 led on 1,500 routed Train examples. The shared P01 instruction retains this approach. |
| A repeated tariff can look like an offer. | We compared accepting every proposed change with a learned gate. | A04 prevented 20 harmful edits while missing 11 useful ones on Validation. |

[Quality and computational efficiency](experiments/hybrid/final_optimization/report.md) · [Statistical significance of improvements](experiments/statistical_analysis/results.png)

## Documentation

| Guide | Contents |
|---|---|
| [Task](docs/task/README.md) | Data, output and scoring |
| [LLM research](docs/llm_research/README.md) | Historical model, judge and selector comparisons |
| [Classical ML](docs/classical_ml/README.md) | Extraction, ranking, thresholds and errors |
| [Hybrid](docs/hybrid/README.md) | Routing, review, prompt selection and correction filtering |
| [Statistics](docs/statistical_analysis/README.md) | Uncertainty and paired tests |
| [Results](docs/final_results/README.md) | Quality, latency, usage and trade-offs |
| [Reproduction](docs/reproduction/README.md) | Commands and private inputs |
