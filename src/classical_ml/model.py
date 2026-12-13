"""Training and inference for buyer price extraction."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from .candidates import price_candidates, split_groups
from .decision import predictions
from .ranker import fit_stack, score_inputs, score_turns, train_turns


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / path.name
        joblib.dump(model, f, compress=3)
        f.replace(path)


@threadpool_limits.wrap(limits=3)
def fit(chats, settings):
    params = settings["estimator_parameters"]
    branches = []
    groups = split_groups(chats)
    for expanded in (False, True):
        print(
            f"Fitting ranker with {'extended' if expanded else 'local'} context",
            flush=True,
        )
        branch, x, y = fit_stack(chats, groups, params, expanded)
        branch["trees"] = LGBMClassifier(**params["booster"]).fit(x, y)
        branches.append(branch)
    print("Fitting trade ranker", flush=True)
    spec = settings["specialist"]
    extra = deepcopy(params)
    extra["candidate_linear"]["C"] = spec["candidate_C"]
    extra["selector"]["k"] = spec["selector_k"]
    extra["booster"].update(spec["booster"])
    subset = [c for c in chats if c.vertical in ("Goods", "Transport")]
    branch, x, y = fit_stack(subset, split_groups(subset), extra, False, True)
    branch["trees"] = LGBMClassifier(**extra["booster"]).fit(x, y)
    branch["cat"] = CatBoostClassifier(**spec["confirmation"]).fit(x, y)
    branches.append(branch)
    turns = train_turns(chats, [price_candidates(c) for c in chats])
    return dict(branches=branches, turns=turns, policy=settings["decision"])


@threadpool_limits.wrap(limits=3)
def predict(chats, model):
    if not chats:
        return []
    pools = [price_candidates(c) for c in chats]
    sizes = np.array([len(pool) for pool in pools])
    support, linear, tree = (
        np.zeros(len(chats)),
        np.zeros(sum(sizes)),
        np.zeros(sum(sizes)),
    )
    checks = {}
    turns = score_turns(model["turns"], chats, pools)
    for branch in model["branches"]:
        weights = np.array([weights_for(c.vertical, branch) for c in chats])
        active = weights > 0
        if branch.get("specialist"):
            active |= np.array([c.vertical == "Goods" for c in chats])
        if not active.any():
            continue
        _, prior, lr, x = score_inputs(
            [c for c, use in zip(chats, active) if use], branch
        )
        if branch.get("specialist"):
            # Combine the general and market-specific chat evidence in log-odds space.
            transport = weights[active] > 0
            combined = support[active]
            combined[transport] = expit(
                0.5 * (logit(2 * combined[transport]) + logit(prior[transport]))
            )
            support[active] = combined
        else:
            support[active] += prior * weights[active]
        if x is None:
            continue
        if branch.get("specialist"):
            selected = np.flatnonzero(active)
            goods = np.array([chats[k].vertical == "Goods" for k in selected])
            idx = selected[goods]
            subset = np.repeat(goods, sizes[selected])
            if subset.any():
                confirmation = branch["cat"].predict_proba(x[subset], thread_count=3)[
                    :, 1
                ]
                extra = predictions(
                    [chats[k] for k in idx],
                    [pools[k] for k in idx],
                    prior[goods],
                    lr[subset],
                    confirmation,
                    [turns[k] for k in idx],
                    {"Goods": model["policy"]["Goods"]["confirmation"]},
                )
                checks = dict(zip(idx, extra, strict=True))
        indexes = np.repeat(active, sizes)
        scale = np.repeat(weights[active], sizes[active])
        linear[indexes] += lr * scale
        tree[indexes] += branch["trees"].booster_.predict(x, num_threads=3) * scale
    results = predictions(chats, pools, support, linear, tree, turns, model["policy"])
    for k, confirmation in checks.items():
        confirm_price(results[k], confirmation)
    return results


def confirm_price(local, confirmation):
    """Require two buyer-offer decisions. Prefer the full quote for nested spans."""
    a, b = local["prediction"], confirmation["prediction"]
    if "NONE" in (a, b):
        local["prediction"] = "NONE"
    elif b not in a:
        local["prediction"] = b


def weights_for(vertical, branch):
    if branch.get("specialist"):
        return 0.5 if vertical == "Transport" else 0.0
    if vertical == "Goods":
        return 0.0 if branch["expanded"] else 1.0
    return 0.25 if vertical == "Transport" else 0.5
