"""Reproduce the selected pipeline without running the research scripts."""

import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ..classical_ml.model import save_model
from ..classical_ml.training import oof_predictions, without_matches
from .acceptance import Acceptance, acceptance_features, is_correction
from .pipeline import apply_reviews, route_rows
from .reviewer import (
    MAX_OUTPUT,
    MODEL,
    load_prompts,
    request_key,
    review_batch,
    review_cache,
    validate_review,
)
from .router import ErrorRouter, error_features


def train_router(train, rows, name, fit_full, need_oof):
    """Use the same held groups and near-duplicate exclusions as Stage 2."""
    x = [error_features(r, c.messages) for r, c in zip(rows, train, strict=True)]
    y = np.array([int(r["prediction"] != r["target"]) for r in rows])
    risk = np.empty(len(rows))
    if need_oof:
        fold = np.array([r["fold"] for r in rows])
        for f in range(4):
            fit, held = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            fit = fit[
                without_matches([train[i] for i in fit], [train[i] for i in held])
            ]
            local = ErrorRouter(name).fit([x[i] for i in fit], y[fit])
            risk[held] = local.scores([x[i] for i in held])
            print(f"Router OOF {f + 1}/4", flush=True)
    model = ErrorRouter(name).fit(x, y) if fit_full else None
    return model, risk


def train_acceptance(rows, risk, prompt, reviews, settings):
    """Fit the selected classifier on valid changes in the original 20% training batch."""
    x, y = [], []
    for r in rows:
        i = r["row_index"]
        key, _ = request_key(prompt, r)
        price, error = validate_review(
            reviews[key]["raw_response"], r["messages"], r["prediction"]
        )
        if is_correction(r["prediction"], price, error):
            x.append(acceptance_features(r, price, risk[i], r["messages"]))
            y.append(int(r["target"] == price))
    print(f"Fitting Acceptance on {len(y)} changes", flush=True)
    return Acceptance(settings["name"], settings["threshold"], settings["params"]).fit(
        x, np.array(y)
    )


def get_reviews(root, work, cfg, rows, prompt, split, mode, limit):
    """Only submit missing request hashes. Keep new raw responses private."""
    data = root / "data/hybrid"
    file = work / f"{split}.csv"
    sources = [
        data / "llm_reviewer" / f"{split}.csv",
        data / "f02" / f"{split}.csv",
        data
        / "prompt_optimization"
        / ("train.csv" if split == "train_oof" else "test.csv"),
    ]
    jobs = [(cfg["reviewer"], prompt, r, split) for r in rows]
    cached = review_cache([*sources, file])
    missing = [job for job in jobs if request_key(prompt, job[2])[0] not in cached]
    if mode == "estimate" or missing:
        spent = review_batch(
            missing, file, sources, root / ".env", live=mode == "live", limit=limit
        )
        if mode == "offline" and missing:
            raise RuntimeError(
                f"Missing {split} reviews. Offline mode made no API requests."
            )
        if mode == "live":
            cached.update(review_cache([file]))
            limit -= spent
    else:
        print(f"{split}: all {len(rows)} selected rows covered by cache", flush=True)
    return cached, limit


@threadpool_limits.wrap(limits=3)
def hybrid(
    root,
    work,
    train,
    rows,
    classical,
    manifest,
    mode,
    limit,
):
    """Run the locked recipe on the original competition inputs."""

    def config(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    cfg = config("artifacts/hybrid/final/config.json")
    router_cfg = config(Path(cfg["router"]) / "config.json")
    reviewer_cfg = config("artifacts/hybrid/reviewer/config.json")
    acceptance_cfg = (
        config(Path(cfg["acceptance"]) / "config.json") if cfg["acceptance"] else None
    )
    prompt = load_prompts(root, cfg)
    if (
        reviewer_cfg["experiment"] != "L03"
        or (cfg["model"], cfg["max_output"], cfg["temperature"], cfg["reasoning"])
        != (MODEL, MAX_OUTPUT, 0, False)
        or cfg["router_id"] != router_cfg["router"]
        or (
            acceptance_cfg
            and (
                reviewer_cfg["experiment"] != acceptance_cfg["reviewer"]
                or cfg["policy"] != acceptance_cfg["policy"]
            )
        )
    ):
        raise ValueError("Incompatible frozen configuration")
    ingredients = [cfg, router_cfg, reviewer_cfg, acceptance_cfg]
    work = work / sha256(json.dumps(ingredients, sort_keys=True).encode()).hexdigest()
    router = acceptance = None
    if (work / "router.joblib").exists():
        router = joblib.load(work / "router.joblib")
    if (work / "acceptance.joblib").exists():
        acceptance = joblib.load(work / "acceptance.joblib")
    need_risk = acceptance_cfg is not None and acceptance is None
    if router is None or need_risk:
        oof = oof_predictions(train, classical, manifest, work.parent)
        scores_file = work / "risk.joblib"
        fit_risk = need_risk and not scores_file.exists()
        if router is None or fit_risk:
            fitted, risk = train_router(
                train, oof, cfg["router_id"], router is None, fit_risk
            )
            if router is None:
                router = fitted
                save_model(router, work / "router.joblib")
            if fit_risk:
                save_model(risk, scores_file)
        if need_risk:
            risk = joblib.load(scores_file)
            keep = router.review_mask(risk, "budget", acceptance_cfg["budget"])
            batch = [r for i, r in enumerate(oof) if keep[i]]
            responses, limit = get_reviews(
                root, work, cfg, batch, prompt, "train_oof", mode, limit
            )
            if mode != "estimate":
                acceptance = train_acceptance(
                    batch, risk, prompt, responses, acceptance_cfg
                )
                save_model(acceptance, work / "acceptance.joblib")

    risk = router.scores([error_features(r, r["messages"]) for r in rows])
    route_rows(router, rows, risk, cfg)
    batch = [r for r in rows if r["selected"]]
    reviews, _ = get_reviews(root, work, cfg, batch, prompt, "test", mode, limit)
    if mode == "estimate":
        return
    if acceptance is None:
        acceptance = Acceptance("A01")
    else:
        acceptance.threshold = cfg["acceptance_threshold"]
    results = apply_reviews(rows, prompt, reviews, acceptance, cfg["reviewer"])
    return [r["final_prediction"] for r in results]
