"""Grouped threshold and hyperparameter search on valid reviewer changes."""

import csv
import json
import sys
from pathlib import Path
from itertools import combinations
from time import perf_counter

import numpy as np
from matplotlib.figure import Figure
from sklearn.model_selection import ParameterGrid, ParameterSampler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from experiments.common import write_csv
from src.classical_ml.training import without_matches
from src.classical_ml.candidates import load_chats, split_groups
from src.data import read_predictions
from src.hybrid.acceptance import Acceptance, acceptance_features, is_correction
from src.metrics import VERTICALS, stepik_score

DATA = ROOT / "data/hybrid/correction_acceptance"
ART = ROOT / "artifacts/hybrid/acceptance"
NAMES = {
    "A00": "Keep ML",
    "A01": "Always Accept",
    "A02": "Rules",
    "A03": "Logistic Regression",
    "A04": "CatBoost",
}
FOLDS = (0, 1, 2, 3)


def load_split(split):
    train = split == "train_oof"
    reviewer = json.loads((ROOT / "artifacts/hybrid/reviewer/config.json").read_text())[
        "experiment"
    ]
    meta = json.loads((ROOT / "artifacts/classical_ml/manifest.json").read_text())
    path = meta["inputs"]["train" if train else "val"]["path"]
    chats = load_chats(ROOT / path)
    rows = list(read_predictions(ROOT / meta["outputs"][split]["path"]))
    with (ROOT / f"data/hybrid/llm_reviewer/{split}.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        reviews = [r for r in csv.DictReader(f) if r["experiment"] == reviewer]
    llm = {int(r["row_index"]): r for r in reviews}
    with (ROOT / f"data/hybrid/confidence_router/{split}.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        router = list(csv.DictReader(f))
    order = sorted(range(len(router)), key=lambda i: -float(router[i]["R08_score"]))
    if len(reviews) != len(llm) or set(llm) != set(order[: len(rows) // 5]):
        raise ValueError("Expected exactly the reviewed R08 top 20%")
    pilot = {i for i, r in llm.items() if int(r["pilot"])}
    if len(pilot) != (1500 if train else 0):
        raise ValueError("Incorrect pilot assignment")
    excluded = {rows[i]["group_id"] for i in pilot}
    records, features = [], []
    groups = split_groups(chats) if train else None
    membership = {}
    for i, (r, q, c) in enumerate(zip(rows, router, chats, strict=True)):
        if not (
            i == r["row_index"] == int(q["row_index"])
            and r["chat_id"] == c.chat_id == q["chat_id"]
            and r["target"] == c.target
            and r["vertical"] == q["vertical"] == c.vertical
        ):
            raise ValueError(f"Alignment error at {split}:{i}")
        if train:
            g = r["group_id"]
            if (
                groups[i] != g
                or g != int(q["group_id"])
                or int(q["fold"]) != r["fold"]
                or membership.setdefault(g, r["fold"]) != r["fold"]
            ):
                raise ValueError("Group or fold mismatch")
        r["eval"] = r.get("group_id") not in excluded
        r["proposal"] = r["prediction"]
        if i not in llm:
            continue
        v = llm[i]
        if any(v[k] != r[k] for k in ("prediction", "target", "chat_id", "vertical")):
            raise ValueError("Reviewer mismatch")
        new = v["validated_prediction"]
        if not is_correction(
            r["prediction"], new, v["invalid_reason"] or v["api_error"]
        ):
            continue
        if new != "NONE" and not any(
            not m["side"] and new in m["text"] for m in c.messages
        ):
            raise ValueError("Expected buyer quote")
        r["proposal"] = new
        info = {k: r[k] for k in ("row_index", "chat_id", "fold", "group_id") if k in r}
        info.update(
            in_evaluation=int(r["eval"]),
            prediction=r["prediction"],
            llm_prediction=new,
            target=int(new == r["target"]),
        )
        records.append(info)
        features.append(acceptance_features(r, new, q["R08_score"], c.messages))
    if train:
        changed = [chats[r["row_index"]] for r in records]
        for fold in FOLDS:
            fit = [c for c, r in zip(changed, records) if r["fold"] != fold]
            held = [c for c, r in zip(changed, records) if r["fold"] == fold]
            if len(without_matches(fit, held)) != len(fit):
                raise ValueError("Near duplicate changes cross folds")
    return rows, records, features


def evaluate(rows, records, accepted):
    decisions = {
        r["row_index"]
        for r, a in zip(records, accepted, strict=True)
        if a and r["in_evaluation"]
    }
    chats, prices = [], {}
    fixed = harmed = 0
    for i, row in enumerate(rows):
        if not row["eval"]:
            continue
        chats.append(dict(chat_id=i, target=row["target"], vertical=row["vertical"]))
        answer = row["proposal"] if i in decisions else row["prediction"]
        prices[i] = {"target_price": answer}
        fixed += i in decisions and answer == row["target"]
        harmed += i in decisions and row["prediction"] == row["target"]
    score = stepik_score(chats, prices)
    return dict(
        macro=score["macro_f1"],
        verticals=[score["by_vertical"][v]["f1"] for v in VERTICALS],
        fixed=fixed,
        harmed=harmed,
        accepted=len(decisions),
        rate=len(decisions) / sum(r["in_evaluation"] for r in records),
        precision=fixed / len(decisions) if decisions else None,
    )


class Objective:
    """Precompute the exact change in Stepik counts for each possible replacement."""

    def __init__(self, rows, records):
        self.base = np.zeros((4, 4, 2))
        self.delta = np.zeros((len(records), 4, 2))
        self.fold = np.array([r["fold"] for r in records])
        self.include = np.array([bool(r["in_evaluation"]) for r in records])
        for r in rows:
            if r["eval"]:
                p, t = r["prediction"], r["target"]
                self.base[r["fold"], VERTICALS.index(r["vertical"])] += [
                    2 * int(p == t != "NONE"),
                    int(p != "NONE") + int(t != "NONE"),
                ]
        for j, rec in enumerate(records):
            row = rows[rec["row_index"]]
            p, q, t = row["prediction"], row["proposal"], row["target"]
            self.delta[j, VERTICALS.index(row["vertical"])] = [
                2 * (int(q == t != "NONE") - int(p == t != "NONE")),
                int(q != "NONE") - int(p != "NONE"),
            ]

    def curve(self, scores, folds=FOLDS):
        idx = np.flatnonzero(self.include & np.isin(self.fold, folds))
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        values = scores[idx]
        if not np.isfinite(values).all():
            raise ValueError("Incomplete grouped scores")
        # One point per complete tie group. Use the midpoint between observed scores.
        end = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(idx) - 1]
        unique = values[end]
        cutoffs = np.r_[1.0, (unique[1:] + unique[:-1]) / 2, 0.0]
        totals = self.base[list(folds)].sum(axis=0) + np.concatenate(
            [np.zeros((1, 4, 2)), self.delta[idx].cumsum(axis=0)[end]]
        )
        macro = (totals[:, :, 0] / totals[:, :, 1]).mean(axis=1)
        if unique[0] == 1.0:
            cutoffs, macro = cutoffs[1:], macro[1:]
        return cutoffs, macro

    def tune(self, scores, folds):
        cuts, macro = self.curve(scores, folds)
        best = int(macro.argmax())
        return float(macro[best]), float(cuts[best])


def grids():
    lr = list(
        ParameterGrid(
            dict(
                C=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
                l1_ratio=[0.0, 1.0],
                class_weight=[None, "balanced"],
            )
        )
    )
    cb = list(
        ParameterSampler(
            dict(
                depth=[2, 3, 4, 5, 6],
                iterations=[60, 110, 180, 280, 400],
                learning_rate=[0.025, 0.045, 0.075, 0.12],
                l2_leaf_reg=[1, 3, 6, 12, 24],
                random_strength=[0.25, 1.0, 2.0],
                rsm=[0.65, 0.85, 1.0],
            ),
            n_iter=36,
            random_state=42,
        )
    )
    return {"A02": [{}], "A03": lr, "A04": cb}


def search(name, grid, x, y, obj):
    """Reuse inner fits. Each held pair of folds has the same two fitting folds."""
    outer_best = {f: None for f in FOLDS}
    final = None
    start = perf_counter()
    for j, params in enumerate(grid, 1):
        pooled = np.full(len(x), np.nan)
        inner = np.full((4, len(x)), np.nan)
        for size in (1, 2):
            for held in combinations(FOLDS, size):
                mask = np.isin(obj.fold, held)
                fit = np.flatnonzero(~mask & obj.include)
                check = np.flatnonzero(mask)
                model = Acceptance(name, params=params).fit([x[i] for i in fit], y[fit])
                scores = model.scores([x[i] for i in check])
                if size == 1:
                    pooled[check] = scores
                else:
                    for f in held:
                        other = obj.fold[check] != f
                        inner[f, check[other]] = scores[other]
        for f in FOLDS:
            quality, cut = obj.tune(inner[f], [i for i in FOLDS if i != f])
            if outer_best[f] is None or quality > outer_best[f][0]:
                outer_best[f] = quality, cut, params, pooled[obj.fold == f]
        quality, cut = obj.tune(pooled, FOLDS)
        if final is None or quality > final[0]:
            final = quality, cut, params, pooled
        if j % 6 == 0 or j == len(grid):
            print(
                name,
                j,
                "/",
                len(grid),
                round(perf_counter() - start, 1),
                "sec",
                flush=True,
            )
    scores = np.empty(len(x))
    thresholds = np.empty(len(x))
    for f, (_, cut, params, prob) in outer_best.items():
        scores[obj.fold == f] = prob
        thresholds[obj.fold == f] = cut
    _, cut, params, pooled = final
    return dict(
        scores=scores,
        cuts=thresholds,
        params=params,
        threshold=cut,
        curve=obj.curve(pooled),
        tuned=final[0],
    )


def train_cv(rows, records, x):
    obj = Objective(rows, records)
    y = np.array([r["target"] for r in records])
    candidates = {}
    for name in ("A00", "A01"):
        candidates[name] = dict(
            scores=Acceptance(name).scores(x),
            cuts=np.full(len(x), 0.5),
            params={},
            threshold=0.5,
        )
    for name, grid in grids().items():
        candidates[name] = search(name, grid, x, y, obj)
    for name, c in candidates.items():
        if name in ("A02", "A03", "A04"):
            c["outer_curve"] = obj.curve(c["scores"])
        c["accepted"] = c["scores"] >= c["cuts"]
        c["metrics"] = evaluate(rows, records, c["accepted"])
        print(name, c["metrics"], c["params"], c["threshold"], flush=True)
    return candidates


def export(split, records, x, candidates):
    rows = []
    for i, (r, f) in enumerate(zip(records, x, strict=True)):
        row = {**r, **f}
        for name, c in candidates.items():
            row[name + "_score"] = float(c["scores"][i])
            row[name + "_threshold"] = float(c["cuts"][i])
            row[name + "_accept"] = int(c["accepted"][i])
        rows.append(row)
    write_csv(DATA / f"{split}.csv", rows, list(rows[0]))


def compare():
    rows, records, x = load_split("train_oof")
    candidates = train_cv(rows, records, x)
    export("train_oof", records, x, candidates)
    chosen = max(candidates, key=lambda k: candidates[k]["metrics"]["macro"])
    best = candidates[chosen]
    print("Locked on Train OOF:", chosen, best["params"], best["threshold"], flush=True)
    model = Acceptance(chosen, best["threshold"], best["params"])
    model.fit(x, np.array([r["target"] for r in records]))
    importance = sorted(model.importance().items(), key=lambda z: -abs(z[1]))
    val, rec, vx = load_split("validation")
    results = {}
    for name in dict.fromkeys(("A00", "A01", chosen)):
        m = model if name == chosen else Acceptance(name)
        scores = m.scores(vx)
        accepted = m.decisions(scores)
        results[name] = dict(
            scores=scores,
            cuts=np.full(len(scores), m.threshold),
            accepted=accepted,
            metrics=evaluate(val, rec, accepted),
        )
        print("Validation", name, results[name]["metrics"], flush=True)
    export("validation", rec, vx, {chosen: results[chosen]})
    # Validation is a one-way deployment check, never a second search.
    fallback = max(("A00", "A01"), key=lambda k: results[k]["metrics"]["macro"])
    deploy = (
        chosen
        if results[chosen]["metrics"]["macro"] > results[fallback]["metrics"]["macro"]
        else fallback
    )
    saved = model if deploy == chosen else Acceptance(deploy)
    saved.save(
        ART,
        router="R08",
        reviewer=json.loads(
            (ROOT / "artifacts/hybrid/reviewer/config.json").read_text()
        )["experiment"],
        budget=0.20,
        cv_winner=chosen,
        training_changes=len(x) if saved.model is not None else 0,
        features=list(x[0]) if deploy not in ("A00", "A01") else [],
        selection="nested grouped Train OOF Stepik Macro-F1",
        validation_pass=deploy == chosen,
    )
    restored = Acceptance.load(ART)
    np.testing.assert_allclose(
        restored.scores(vx), results[deploy]["scores"], atol=1e-12, rtol=0
    )
    if saved.model is None and (ART / "acceptance.joblib").exists():
        (ART / "acceptance.joblib").unlink()
    return candidates, results, chosen, deploy, importance


def table(results):
    base = results["A00"]["metrics"]["macro"]
    always = results["A01"]["metrics"]["macro"]
    rows = [
        "| Policy | Macro-F1 | Δ ML, pp | Δ A01, pp | Fixed | Harmed | Accepted | Acceptance Rate | Correction Precision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_vertical = [
        "| Policy | " + " | ".join(VERTICALS) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, c in results.items():
        m = c["metrics"]
        f = m["macro"]
        precision = "—" if m["precision"] is None else f"{m['precision']:.2%}"
        rows.append(
            f"| {name} · {NAMES[name]} | {f:.3%} | {100 * (f - base):+.3f} | {100 * (f - always):+.3f} | "
            f"{m['fixed']} | {m['harmed']} | {m['accepted']} | {m['rate']:.2%} | {precision} |"
        )
        by_vertical.append(
            f"| {name} | " + " | ".join(f"{v:.3%}" for v in m["verticals"]) + " |"
        )
    return "\n".join(rows + ["", "### F1 by vertical", ""] + by_vertical)


def plot(candidates, validation, chosen, deploy):
    from matplotlib.ticker import PercentFormatter

    navy, gray, green, orange, blue = (
        "#15324b",
        "#51677a",
        "#007565",
        "#b24b2a",
        "#426aab",
    )
    fig = Figure(figsize=(13, 9.3), facecolor="white")
    fig.text(
        0.055, 0.93, "When to accept a correction", color=navy, weight="bold", size=22
    )
    v = validation[chosen]["metrics"]
    a = validation["A01"]["metrics"]
    fig.text(
        0.055,
        0.875,
        f"Validation   /   accept all   {a['macro']:.3%}     ·     "
        f"{chosen}   {v['macro']:.3%}     ·     Δ   {100 * (v['macro'] - a['macro']):+.3f} pp",
        size=13,
        color=gray,
    )
    ax = fig.add_axes([0.09, 0.54, 0.35, 0.23])
    bx = fig.add_axes([0.565, 0.54, 0.38, 0.23])
    cx = fig.add_axes([0.09, 0.125, 0.855, 0.26])
    for axis, title in [
        (ax, "Macro-F1 on Train OOF"),
        (bx, "Changes on Train OOF"),
        (cx, "Macro-F1 by acceptance cutoff on Train OOF"),
    ]:
        axis.set_title(title, loc="left", size=14, pad=14, color=navy, weight="bold")
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color="#dfe6ed")
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=6, colors=gray)
    x = np.arange(len(candidates))
    values = [c["metrics"]["macro"] for c in candidates.values()]
    ax.set_ylim(min(values) - 0.012, max(values) + 0.014)
    for i, (name, f) in enumerate(zip(candidates, values)):
        color = green if name == chosen else blue
        ax.vlines(i, min(values) - 0.012, f, lw=3, color=color, alpha=0.4)
        ax.scatter(i, f, s=60, color=color)
        ax.annotate(
            f"{f:.2%}",
            (i, f),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=color,
            size=10,
        )
    ax.set_xlim(-0.48, 4.48)
    ax.set_xticks(x, list(candidates))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bx.set_xticks(x, list(candidates))
    for j, (k, color, label) in enumerate(
        [("fixed", green, "Fixed"), ("harmed", orange, "Harmed")]
    ):
        bars = bx.bar(
            x + (j - 0.5) * 0.37,
            [c["metrics"][k] for c in candidates.values()],
            width=0.36,
            color=color,
            label=label,
        )
        bx.bar_label(bars, padding=3, fontsize=9, color=navy)
    bx.set_ylim(0, 390)
    bx.legend(ncol=2, frameon=False, loc="upper left", fontsize=10)
    for name, color in zip(("A02", "A03", "A04"), (orange, green, blue)):
        c = candidates[name]
        cuts, macro = c["outer_curve"]
        cx.plot(cuts, macro, color=color, lw=1.8, label=name + " · " + NAMES[name])

    cx.axhline(
        candidates["A01"]["metrics"]["macro"],
        label="A01 · Always Accept",
        ls="--",
        color=gray,
        lw=1,
    )
    cx.set_xlim(0, 1)
    cx.set_xticks(np.arange(0, 1.01, 0.1))
    cx.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    cx.legend(
        ncol=4,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.35),
        fontsize=10,
    )
    fig.text(
        0.055,
        0.019,
        "Top panels show outer folds. Curves show one shared cutoff applied to the outer-fold scores.",
        fontsize=10,
        color=gray,
    )
    fig.savefig(HERE / "results.png", dpi=135)


def report(candidates, validation, chosen, deploy, importance):
    a = validation["A01"]["metrics"]
    b = validation[chosen]["metrics"]
    cv = candidates[chosen]["metrics"]
    gain = 100 * (b["macro"] - a["macro"])
    params = []
    for k in ("A02", "A03", "A04"):
        c = candidates[k]
        desc = (
            ", ".join(f"{key}={value}" for key, value in c["params"].items())
            or "Fixed weights"
        )
        params.append(f"| {k} | {desc} | {c['threshold']:.8f} | {c['tuned']:.3%} |")
    if importance:
        method = (
            "Коэффициенты Logistic Regression после стандартизации, по убыванию абсолютной величины. Положительные значения повышают балл принятия, отрицательные снижают его."
            if chosen == "A03"
            else "CatBoost PredictionValuesChange in percent."
        )
        weights = "\n".join(f"| `{k}` | {v:.4f} |" for k, v in importance[:12])
        description = f"{method} Correlated features may share importance.\n\n| Feature | Weight |\n|---|---:|\n{weights}"
    else:
        description = "У выбранного решения нет обучаемых весов."
    doc = f"""# Stage 5. Correction acceptance

Nested grouped cross-validation selected **{chosen}** at {cv["macro"]:.3%} on eligible Train rows. A single operating threshold and model parameters were then selected on pooled OOF scores. The decision to retain a filter requires a gain over both simple policies on Validation. The resulting policy is **{deploy}**.

## Train OOF excluding pilot groups

{table(candidates)}

## Full Validation

{table(validation)}

The selected candidate accepted {b["accepted"]} of {a["accepted"]} changes. It prevented {a["harmed"] - b["harmed"]} harmful edits and missed {a["fixed"] - b["fixed"]} successful changes relative to accepting every valid correction. The change in macro-F1 was {gain:+.3f} percentage points.

## Threshold search

| Method | Parameters | Cutoff | Pooled Train F1 |
|---|---|---:|---:|
{chr(10).join(params)}

Thirty-six logistic settings and 36 sampled CatBoost settings were evaluated. The objective uses exact quote counts over all eligible dialogues, retaining the original prediction for all unchanged rows. Pilot groups are excluded from evaluation and tuning. The final fit includes all changed training rows.

## Feature weights

{description}

![Results](results.png)
"""
    (HERE / "report.md").write_text(doc)


if __name__ == "__main__":
    with threadpool_limits(1, user_api="blas"):
        result = compare()
    report(*result)
    plot(*result[:4])
