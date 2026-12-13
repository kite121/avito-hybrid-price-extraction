"""Compare routers on frozen Stage 0 predictions."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import write_csv
from src.classical_ml.training import without_matches
from src.classical_ml.candidates import load_chats, split_groups
from src.data import read_predictions
from src.hybrid.router import ErrorRouter, ROUTERS, error_features

DATA = ROOT / "data/hybrid/confidence_router"
MODEL = ROOT / "artifacts/hybrid/router"
STAGE0 = ROOT / "artifacts/classical_ml/manifest.json"
BUDGETS = (5, 10, 20, 30)
RANDOM = "Random"
ERRORS = ROOT / "experiments/classical_ml/error_analysis/errors.json"


def load_split(name, meta):
    info = meta["outputs"][name]
    chats = load_chats(
        ROOT / meta["inputs"]["train" if name == "train_oof" else "val"]["path"]
    )
    records, features = [], []
    for i, (row, chat) in enumerate(
        zip(read_predictions(ROOT / info["path"]), chats, strict=True)
    ):
        if (row["row_index"], row["chat_id"], row["vertical"], row["target"]) != (
            i,
            chat.chat_id,
            chat.vertical,
            chat.target,
        ):
            raise ValueError(f"Alignment mismatch at {name} row {i}")
        record = {
            k: row[k] for k in ("row_index", "chat_id", "fold", "group_id") if k in row
        }
        record["target"] = int(row["prediction"] != row["target"])
        records.append(record)
        features.append(error_features(row, chat.messages))
    return chats, records, features, np.array([r["target"] for r in records])


def grouped_oof(chats, records, x, y, meta):
    errors = json.loads(ERRORS.read_text())
    if [e["row_index"] for e in errors] != np.flatnonzero(y).tolist():
        raise ValueError("Stage 1 and Stage 0 disagree")
    groups = split_groups(chats)
    folds = np.array([r["fold"] for r in records])
    if set(folds) != set(range(4)) or not np.array_equal(
        groups, [r["group_id"] for r in records]
    ):
        raise ValueError("Stage 0 fold or group mismatch")
    scores = {key: np.full(len(y), np.nan) for key in ROUTERS}
    for fold in range(4):
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Group leakage")
        keep = without_matches([chats[i] for i in fit], [chats[i] for i in held])
        fit = fit[keep]
        sizes = meta["folds"][fold]
        if (len(fit), len(held)) != (sizes["fit"], sizes["held"]):
            raise ValueError("Stage 0 fold sizes differ")
        train, check = [x[i] for i in fit], [x[i] for i in held]
        for key in ROUTERS:
            scores[key][held] = ErrorRouter(key).fit(train, y[fit]).scores(check)
        print(f"OOF {fold + 1}/4, fit {len(fit)}, held {len(held)}", flush=True)
    return scores


def evaluate(y, scores, thresholds=None):
    sizes = np.array([len(y) * b // 100 for b in BUDGETS])
    prevalence = y.mean()
    metrics = {
        RANDOM: dict(
            pr=prevalence,
            ap=prevalence,
            roc=0.5,
            precision=np.full(4, prevalence),
            recall=sizes / len(y),
            hits=sizes * prevalence,
        )
    }
    for key, risk in scores.items():
        if not np.isfinite(risk).all():
            raise ValueError("Incomplete scores")
        p, r, _ = precision_recall_curve(y, risk)
        router = ErrorRouter(key)
        if thresholds is None:
            router.select_threshold(y, risk)
        else:
            router.review_threshold = thresholds[key]
        mask = router.review_mask(risk, mode="threshold")
        found = int(y[mask].sum())
        hits = np.array(
            [
                y[router.review_mask(risk, mode="budget", budget=b / 100)].sum()
                for b in BUDGETS
            ]
        )
        metrics[key] = dict(
            pr=auc(r, p),
            ap=average_precision_score(y, risk),
            roc=roc_auc_score(y, risk),
            precision=hits / sizes,
            recall=hits / y.sum(),
            hits=hits,
            cutoff=router.review_threshold,
            count=int(mask.sum()),
            found=found,
            p=found / max(1, mask.sum()),
            r=found / y.sum(),
            f1=2 * found / (mask.sum() + y.sum()),
        )
    return metrics


def export(name, records, x, scores, router):
    risk = scores[router.name]
    flags = {
        mode: router.review_mask(risk, mode=mode) for mode in ("threshold", "budget")
    }
    rows = [
        {
            **r,
            **f,
            **{k + "_score": float(s[i]) for k, s in scores.items()},
            **{"review_" + mode: int(mask[i]) for mode, mask in flags.items()},
        }
        for i, (r, f) in enumerate(zip(records, x, strict=True))
    ]
    write_csv(DATA / f"{name}.csv", rows, list(rows[0]))


def compare():
    meta = json.loads(STAGE0.read_text())
    chats, records, x, y = load_split("train_oof", meta)
    scores = grouped_oof(chats, records, x, y, meta)
    train = evaluate(y, scores)
    for k in ROUTERS:
        print(
            k,
            "F1",
            train[k]["f1"],
            "mean recall",
            train[k]["recall"].mean(),
            "PR",
            train[k]["pr"],
        )
    winner = max(ROUTERS, key=lambda k: train[k]["f1"] + train[k]["recall"].mean())
    print("Train OOF winner", winner, flush=True)
    _, val_records, val_x, val_y = load_split("validation", meta)
    val_scores = {}
    for key in ROUTERS:
        router = ErrorRouter(key).fit(x, y)
        val_scores[key] = router.scores(val_x)
        if key == winner:
            router.review_threshold = train[key]["cutoff"]
            router.save(
                MODEL,
                x,
                train_rows=len(y),
                errors=int(y.sum()),
                budgets_percent=BUDGETS,
                selection="equal weight: OOF error F1 and mean error recall at four budgets",
                threshold_selection="max Train OOF error F1",
                target="prediction != target",
                error_f1=float(train[key]["f1"]),
                mean_recall=float(train[key]["recall"].mean()),
            )
            np.testing.assert_allclose(
                ErrorRouter.load(MODEL).scores(val_x),
                val_scores[key],
                atol=1e-12,
                rtol=0,
            )
    saved = ErrorRouter.load(MODEL)
    export("train_oof", records, x, scores, saved)
    export("validation", val_records, val_x, val_scores, saved)
    print("Exported results", flush=True)


def read_results(name, thresholds=None):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    y = np.array([int(r["target"]) for r in rows])
    scores = {k: np.array([float(r[k + "_score"]) for r in rows]) for k in ROUTERS}
    return y, evaluate(y, scores, thresholds)


def table(y, metrics):
    lines = [
        f"Chats {len(y):_}. Errors {y.sum():_} ({y.mean():.2%}).".replace("_", " "),
        "",
        "| Router | PR-AUC | AP | ROC-AUC | Cutoff | Selected | Found | Precision | Recall | F1 | Mean quota recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, m in metrics.items():
        row = f"| {k} | {m['pr']:.4f} | {m['ap']:.4f} | {m['roc']:.4f} |"
        if k == RANDOM:
            row += " — | — | — | — | — | — |"
        else:
            row += (
                f" {m['cutoff']:.6f} | {m['count']} | {m['found']} | {m['p']:.2%} |"
                f" {m['r']:.2%} | {m['f1']:.2%} |"
            )
        lines.append(row + f" {m['recall'].mean():.2%} |")
    lines += [
        "",
        "Quota cells show **Error Precision / Error Recall**.",
        "",
        "| Router | "
        + " | ".join(f"{b}% · {len(y) * b // 100} chats" for b in BUDGETS)
        + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, m in metrics.items():
        cells = [f"{p:.2%} / {r:.2%}" for p, r in zip(m["precision"], m["recall"])]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(train, val, winner):
    yt, mt = train
    yv, mv = val
    importance = sorted(winner.importance().items(), key=lambda p: -p[1])
    top = "\n".join(f"| `{k}` | {v:.2f}% |" for k, v in importance[:12])
    best = winner.name
    with (DATA / "train_oof.csv").open(encoding="utf-8", newline="") as stream:
        selected = {
            int(r["row_index"])
            for r in csv.DictReader(stream)
            if r["review_threshold"] == "1"
        }
    missed = [
        e for e in json.loads(ERRORS.read_text()) if e["row_index"] not in selected
    ]
    missing_quote = sum(e["gold_in_candidates"] is False for e in missed)
    v = mv[best]
    text = f"""# Error routing

**{best}** maximizes the equally weighted sum of Train error F1 and mean recall at four quotas. Risk scores are uncalibrated. A fixed cutoff of {winner.review_threshold:.5f} catches {v["found"]} of {yv.sum()} errors on {v["count"]} Validation rows. The quota mode uses a stable descending sort and rounds down. Stage 4 overrides the default 10% with 20%.

![Routing](results.png)

## Train OOF

{table(yt, mt)}

## Validation

{table(yv, mv)}

## Models

R01 uses threshold distance and the top-two margin. R02 uses logistic regression with C=1. R03 uses shallow CatBoost. R04 adds reply context, R05 adds quote coverage, R06 separates prices and NONE and R07 ranks groups with PairLogit. R08 adds competing amounts to R03. R09 uses all signals. The fitting folds exclude near matches. The target is an exact quote mismatch.

| Input | Importance |
|---|---:|
{top}

The strongest quote for a NONE decision and uncertainty about conflicting amounts help expose errors. At the selected cutoff {len(missed)} Train errors remain, including {missing_quote} without an exact matching candidate.
"""
    (HERE / "report.md").write_text(text, encoding="utf-8")


def plot(train, val, winner):
    from matplotlib.ticker import PercentFormatter

    ink, grey, teal, blue = "#162e45", "#536c80", "#007464", "#4b63a3"
    fig = plt.figure(figsize=(13, 9.5), facecolor="white")
    key = winner.name
    y, metrics = val
    m = metrics[key]
    fig.text(
        0.055,
        0.932,
        "Risk cutoff and batch quota",
        weight="bold",
        fontsize=22,
        color=ink,
    )
    fig.text(
        0.055,
        0.885,
        f"{key}   /   Validation   ·   {len(y)} chats   ·   {y.sum()} errors Classical ML",
        color=grey,
        fontsize=13,
    )
    for x, label, n, hits, color in [
        (0.055, f"Risk ≥ {winner.review_threshold:.4f}", m["count"], m["found"], teal),
        (0.535, "Quota 10%", len(y) // 10, m["hits"][1], blue),
    ]:
        fig.text(x, 0.806, label, color=color, weight="bold", fontsize=16)
        fig.text(
            x,
            0.744,
            f"{hits} of {y.sum()} errors",
            weight="bold",
            fontsize=22,
            color=ink,
        )
        fig.text(
            x,
            0.700,
            f"{n} reviews   ·   Precision {hits / n:.1%}   ·   Recall {hits / y.sum():.1%}",
            color=grey,
            fontsize=12,
        )

    fig.text(
        0.055, 0.615, "Comparison on Train OOF", weight="bold", color=ink, fontsize=15
    )
    ax = fig.add_axes([0.055, 0.182, 0.49, 0.40])
    ax.set(xlim=(0, 1), ylim=(len(ROUTERS) + 0.5, -0.5))
    ax.axis("off")
    for j, keyname in enumerate(["Model", "Cutoff F1", "Mean recall"]):
        ax.text([0, 0.52, 0.79][j], 0, keyname, color=grey, va="center", fontsize=10)
    for i, (k, name) in enumerate(ROUTERS.items(), 1):
        a = train[1][k]
        ax.axhline(i + 0.5, color="#dbe4eb", lw=0.8)
        if k == key:
            ax.axhspan(i - 0.5, i + 0.5, color="#e1f4ef")
        for x, t in zip(
            [0, 0.52, 0.79],
            [f"{k}  {name}", f"{a['f1']:.2%}", f"{a['recall'].mean():.2%}"],
        ):
            ax.text(
                x,
                i,
                t,
                va="center",
                color=teal if k == key else ink,
                fontsize=10.4,
                weight="bold" if k == key else "normal",
            )
    fig.text(
        0.615,
        0.615,
        "Error Recall on Validation",
        weight="bold",
        color=ink,
        fontsize=15,
    )
    ax = fig.add_axes([0.625, 0.205, 0.317, 0.35])
    for k, color in [(RANDOM, grey), ("R03", blue), (key, teal)]:
        vals = metrics[k]["recall"]
        ax.plot(
            BUDGETS,
            vals,
            color=color,
            marker="o" if k == key else None,
            label=k,
            ls="--" if k != key else "-",
            lw=2.2,
        )
        if k == key:
            for b, value in zip(BUDGETS, vals):
                ax.annotate(
                    f"{value:.1%}",
                    (b, value),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    color=teal,
                    weight="bold",
                    fontsize=10,
                )
    ax.set(
        xlim=(2.8, 32), ylim=(0, 1.12), xticks=BUDGETS, yticks=np.arange(0, 1.1, 0.2)
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=6, colors=grey)
    ax.grid(axis="y", color="#e0e7ed")
    ax.spines[:].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.26),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    fig.text(
        0.055,
        0.06,
        "Cutoffs maximize Train OOF error F1. Mean recall covers quotas of 5%, 10%, 20% and 30%.",
        fontsize=11,
        color=grey,
    )
    fig.savefig(HERE / "results.png", dpi=130, facecolor="white")
    plt.close(fig)


def summarize():
    train = read_results("train_oof")
    val = read_results("validation", {k: train[1][k]["cutoff"] for k in ROUTERS})
    winner = ErrorRouter.load(MODEL)
    report(train, val, winner)
    plot(train, val, winner)


if __name__ == "__main__":
    with threadpool_limits(1, user_api="blas"):
        compare()
    summarize()
