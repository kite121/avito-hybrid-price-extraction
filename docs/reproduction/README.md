# Reproduction

Use Python 3.13 and the locked [dependencies](../../requirements.txt). The code was exercised on macOS with OpenMP available. Install a system OpenMP runtime if your LightGBM installation requires one.

1. Extract the archive and enter its root.
2. Place the original competition files in `data/original/` with their original bytes and row order. The training recipe verifies the filtered split and input signatures.
3. Put the private Stepik `.env` in the same directory as `final.py`. The [template](../../.env_example) contains no key. Fill in a restricted RouterAI credential locally. Process environment values take precedence. Only the approved RouterAI endpoint is accepted.
4. Install and run from the project root.

```bash
python -m pip install -r requirements.txt
python final.py --data-dir data/original --output answer.csv
```

The default frozen policy is Hybrid 20% (F02). The console reports the intermediate Classical ML Validation score. The full hybrid evaluation appears in [Results](../final_results/README.md). The equivalent short command is `python final.py`. It trains the classical model, checks Validation, builds grouped folds, fits the router, reviews Train for acceptance fitting, then reviews Test and verifies every output quote. The final path does not import experiment scripts. The default live spending limit is 25 RUB per invocation. Set a provider-side cap as well. A cold run needs up to 3,835 Train and 669 Test reviews. The recorded equivalent is about 8.67 RUB. Full chat text is transmitted for routed examples. Neither targets nor mined reasons are sent.

| Command | Behavior |
|---|---|
| `python final.py --hybrid estimate` | Fit required local components and estimate missing calls without sending chats |
| `python final.py --hybrid offline` | Reuse existing private reviews, fail on missing responses |
| `python final.py --classical-only --output classical.csv` | Produce an ML-only file without API calls |
| `python final.py --limit 15` | Run with a custom live limit |
| `python run/prepare_stage0.py` | Export private Stage 0 predictions for research |
| `python experiments/classical_ml/model_comparison/compare.py` | Rebuild the classical comparison from aggregate counts |

RouterAI uses `https://routerai.ru/api/v1/chat/completions` with `qwen/qwen3.7-flash`, temperature zero, JSON mode, reasoning disabled, a 48-token output cap and no automatic retries. The prompt map is in [the final configuration](../../artifacts/hybrid/final/config.json).

The full classical fit and prediction took roughly 157 seconds in a local check. The first run additionally fits four classical folds and the hybrid components. A cold end-to-end wall time was not measured. Compatible models and completed API responses are reused from the private `.cache/` directory. Resume with the same command after checking any interrupted request against billing. The model service can return different responses even at temperature zero. Byte equality is expected only with the same cached responses and compatible fitted models.

Research reports and plots are included. Historical LLM plots use aggregate CSVs. The research runners for later stages require generated row-level data. The statistical runner also needs the historical private `data/classical_ml/benchmark.csv`. These inputs, trained weights and cached conversations are excluded from the distribution. The submission path builds its own training data directly from the three official files. The separate `answer.csv` is the frozen Test result. No score is reported for Test.
