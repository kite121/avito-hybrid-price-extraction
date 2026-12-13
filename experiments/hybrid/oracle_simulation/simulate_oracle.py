"""Evaluate ideal corrections on cached Train OOF and Validation scores only."""

import csv
import json
import sys
from math import isfinite
from pathlib import Path
from random import Random

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.metrics import VERTICALS, stepik_score

BUDGETS = (0, 5, 10, 20, 30, 100)
REVIEW_BUDGET = 20  # Percent of dialogues selected for the future Reviewer.
SEED = 42


def load_split(name, router):
    """Match saved rows by position, preserving repeated IDs and exact price text."""
    classical = ROOT / f"data/classical_ml/{name}.csv"
    scores = ROOT / f"data/hybrid/confidence_router/{name}.csv"
    keys = ["row_index", "chat_id", "vertical"]
    if name == "train_oof":
        keys.extend(["group_id", "fold"])
    chats, prices, risks = [], [], []
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    with (
        classical.open(encoding="utf-8", newline="") as c,
        scores.open(encoding="utf-8", newline="") as s,
    ):
        for i, (row, risk) in enumerate(
            zip(csv.DictReader(c), csv.DictReader(s), strict=True)
        ):
            if int(row["row_index"]) != i or any(row[k] != risk[k] for k in keys):
                raise ValueError(f"Alignment mismatch at {name} row {i}")
            error = row["target"] != row["prediction"]
            score = float(risk[router + "_score"])
            if int(risk["target"]) != error or not isfinite(score) or not row["target"]:
                raise ValueError(f"Invalid target or score at {name} row {i}")
            chats.append(
                dict(chat_id=i, vertical=row["vertical"], target=row["target"])
            )
            prices.append(row["prediction"])
            risks.append(score)
    return chats, prices, risks


def simulate(name, router):
    chats, prices, risks = load_split(name, router)
    n = len(chats)
    wrong = {i for i, chat in enumerate(chats) if chat["target"] != prices[i]}
    rng = Random(SEED)
    methods = {"Router": risks, "Random": [rng.random() for _ in range(n)]}
    result = {}
    for method, scores in methods.items():
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        points = {}
        for budget in BUDGETS:
            calls = n * budget // 100
            selected = set(order[:calls])
            fixed = len(selected & wrong)
            predictions = {
                i: {"target_price": chat["target"] if i in selected else prices[i]}
                for i, chat in enumerate(chats)
            }
            metrics = stepik_score(chats, predictions)
            f1 = metrics["macro_f1"]
            gain = 100 * (f1 - points[0]["macro"]) if calls else 0.0
            points[budget] = dict(
                macro=f1,
                calls=calls,
                fixed=fixed,
                gain=gain,
                recall=fixed / len(wrong),
                efficiency=gain * 100 / calls if calls else None,
                verticals=[metrics["by_vertical"][v]["f1"] for v in VERTICALS],
            )
        if points[100]["macro"] != 1 or points[100]["fixed"] != len(wrong):
            raise ValueError("Perfect Oracle did not recover all errors")
        result[method] = points
    return result


def recommend(train):
    """Maximize pooled Train OOF Macro-F1 gain per 100 simulated reviews."""
    return max(BUDGETS[1:], key=lambda b: train["Router"][b]["efficiency"])


def pct(value):
    return f"{value:.2%}"


def number(value, digits=2):
    return f"{value:.{digits}f}"


def table(points):
    lines = [
        "| Quota | Calls | Fixed | Error Recall | Macro-F1 | Δ, pp | pp / 100 | "
        + " | ".join(VERTICALS)
        + " |",
        "|" + "---:|" * (7 + len(VERTICALS)),
    ]
    for b, row in points.items():
        efficiency = number(row["efficiency"], 3) if row["calls"] else "—"
        cells = [
            f"{b}%",
            str(row["calls"]),
            str(row["fixed"]),
            pct(row["recall"]),
            pct(row["macro"]),
            number(row["gain"]),
            efficiency,
            *map(pct, row["verticals"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(train, val, best, router):
    t, v = train["Router"], val["Router"]
    budget = REVIEW_BUDGET
    chosen, random = v[budget], val["Random"][budget]
    text = f"""# Oracle simulation

The highest gain per 100 calls occurs at {best}% on Train. We use {budget}% to prioritize coverage. On Validation the {router} quota covers {chosen["fixed"]} errors in {chosen["calls"]} chats, versus {random["fixed"]} at random. A perfect reviewer substitutes the exact label including NONE. The same number of randomly chosen rows gives a control. The oracle is an upper bound. Real reviewers can also harm correct answers.

![Simulation](results.png)

## Train OOF

### Confidence Router · {router}

{table(t)}

### Random selection · seed {SEED}

{table(train["Random"])}

## Validation

### Confidence Router · {router}

{table(v)}

### Random selection · seed {SEED}

{table(val["Random"])}

The stable ranking selects floor(N × quota) rows. Gains use percentage points versus zero reviews. Efficiency divides gain by calls and multiplies by 100. No API requests or fitted models enter this simulation.
"""
    (HERE / "report.md").write_text(text, encoding="utf-8")


def plot(train, val, budget, router):
    ink, gray, teal, orange = "#142d45", "#486078", "#007569", "#b6521a"
    fig = Figure(figsize=(14, 8.3), facecolor="white")
    fig.text(
        0.055,
        0.917,
        "Macro-F1 with perfect review",
        fontsize=22,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.055,
        0.858,
        f"Quota {budget}% on Validation    ·    {router}   {pct(val['Router'][budget]['macro'])}"
        f"    /    random selection   {pct(val['Random'][budget]['macro'])}",
        color=gray,
        fontsize=14,
    )
    for col, (title, results) in enumerate([("Train OOF", train), ("Validation", val)]):
        x = 0.076 + 0.487 * col
        ax = fig.add_axes([x, 0.365, 0.391, 0.38])
        ax.set_title(
            title + "   ·   Macro-F1",
            loc="left",
            pad=16,
            size=14,
            weight="bold",
            color=ink,
        )
        ax.axvline(budget, color="#b6cec9", ls=":", lw=1.6)
        for method, color, label in [
            ("Random", orange, "Random selection"),
            ("Router", teal, "Router " + router),
        ]:
            points = results[method]
            ax.plot(
                BUDGETS,
                [points[b]["macro"] for b in BUDGETS],
                color=color,
                marker="o",
                markersize=5,
                lw=2.3,
                label=label,
                ls="--" if method == "Random" else "-",
            )
        ax.scatter(
            budget,
            results["Router"][budget]["macro"],
            s=118,
            facecolors="white",
            edgecolors=teal,
            linewidths=2.5,
            zorder=4,
        )
        ax.set(
            xlim=(-2, 102),
            ylim=(0.80, 1.016),
            xticks=BUDGETS,
            yticks=[0.8, 0.85, 0.9, 0.95, 1],
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.grid(axis="y", color="#dfe6ed")
        ax.tick_params(length=0, pad=6, labelsize=10, colors=gray)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Chats reviewed, %", color=gray, labelpad=10)
        for j, b in enumerate(BUDGETS):
            tx = x + j * 0.073
            fig.text(
                tx,
                0.224,
                f"{b}%",
                fontsize=10,
                color=gray,
                weight="bold" if b == budget else "normal",
            )
            for k, (method, color) in enumerate([("Router", teal), ("Random", orange)]):
                fig.text(
                    tx,
                    0.187 - 0.038 * k,
                    pct(results[method][b]["macro"]),
                    color=color,
                    fontsize=10,
                    weight="bold" if b == budget else "normal",
                )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="lower left",
        bbox_to_anchor=(0.064, 0.025),
        frameon=False,
        ncol=2,
        fontsize=11,
        labelcolor=ink,
    )
    fig.text(
        0.563, 0.057, "Circles mark the selected review quota.", color=gray, size=11
    )
    fig.savefig(HERE / "results.png", dpi=140)


if __name__ == "__main__":
    config = json.loads((ROOT / "artifacts/hybrid/router/config.json").read_text())
    router = config["router"]
    train = simulate("train_oof", router)
    best = recommend(train)
    print(f"Peak efficiency on Train OOF: {best}%. Working budget: {REVIEW_BUDGET}%")
    val = simulate("validation", router)
    report(train, val, best, router)
    plot(train, val, REVIEW_BUDGET, router)
