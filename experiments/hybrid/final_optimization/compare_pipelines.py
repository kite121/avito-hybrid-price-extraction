"""Reconstruct the 20% comparison from saved Validation predictions."""

import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from experiments.statistical_analysis.statistical_tests import load, official, read
from src.metrics import VERTICALS


def compare():
    y, v, _, pred = load("validation")
    names = ["Classical ML Baseline", "F00", "F01", "F02"]
    values = (
        np.array(
            [[*official(y, v, pred[k])[1], official(y, v, pred[k])[0]] for k in names]
        )
        * 100
    )
    lines = [
        "# Validation at a fixed 20% quota",
        "",
        "F00 is Optimized Classical ML. F01 takes all valid corrections from P01. F02 keeps only corrections accepted by the A04 filter. F01 and F02 use identical R08 routing. Fixed and harmed are relative to F00.",
        "",
        "| Model | Goods | Transport | Realty | Services | Macro-F1 | Fixed | Harmed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in zip(names, values, strict=True):
        fixed = sum((pred[k] == y) & (pred["F00"] != y))
        harmed = sum((pred[k] != y) & (pred["F00"] == y))
        counts = "— | —" if k == names[0] else f"{fixed} | {harmed}"
        lines.append(
            "| "
            + k
            + " | "
            + " | ".join(f"{n:.3f}%" for n in s)
            + " | "
            + counts
            + " |"
        )
    audit = [
        r
        for r in read(ROOT / "data/hybrid/llm_reviewer/validation.csv")
        if r["experiment"] == "L03"
    ]

    def total(key):
        return sum(float(r[key]) for r in audit)

    lines += [
        "",
        f"The shared batch includes {len(audit)} reviews, {total('input_tokens'):,.0f} input tokens and {total('output_tokens'):,.0f} output tokens. The recorded equivalent cost was {total('cost_rub'):.4f} RUB. Summed request latency was {total('latency_s'):.1f} seconds.",
        "",
        f"F02 gained {values[-1, -1] - values[1, -1]:.3f} pp over F00 and {values[-1, -1] - values[2, -1]:.3f} pp over F01. Validation informed the release decision. See the [paired analysis](../../statistical_analysis/report.md) for uncertainty.",
        "",
        "![Validation comparison](results.png)",
    ]
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    fig = Figure(figsize=(11, 5.3), layout="constrained")
    ax = fig.subplots()
    for j, (key, c) in enumerate(
        zip(
            ("Optimized Classical ML", "Reviewer · all valid", "Final · A04"),
            ("#8da9c0", "#436386", "#007d70"),
        )
    ):
        bars = ax.bar(
            np.arange(5) + (j - 1) * 0.27, values[j + 1], 0.26, label=key, color=c
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    ax.set_xticks(range(5), [*VERTICALS, "Macro-F1"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Exact quote F1 (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.06), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Hybrid 20%   /   Validation by vertical", weight="bold", size=16)
    fig.savefig(HERE / "results.png", dpi=154)
    fig = Figure(figsize=(10.5, 4.7), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh(
        [
            "Classical ML Baseline",
            "Optimized Classical ML",
            "Hybrid · all valid changes",
            "Final · Hybrid 20%",
        ],
        values[:, -1],
        color=["#9baabb", "#6389a9", "#425d80", "#007d70"],
        height=0.58,
    )
    ax.bar_label(bars, fmt="%.3f%%", padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Macro-F1 (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Final   /   3,621 Validation dialogues", weight="bold", size=16)
    fig.savefig(ROOT / "artifacts/hybrid/final/results.png", dpi=154)


if __name__ == "__main__":
    compare()
