"""Prompt comparison on a seeded, group-disjoint subset of the routed Train OOF."""

import argparse
import csv
import sys
from pathlib import Path
from random import Random

from matplotlib.figure import Figure
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from experiments.hybrid.llm_reviewer.compare_reviewers import load_split, measure
from src.hybrid.reviewer import review_batch, request_key
from src.metrics import VERTICALS

DATA = ROOT / "data/hybrid/prompt_optimization"
PROMPTS = {f"P0{i}": ROOT / f"prompts/hybrid/reviewer_v0{i}.md" for i in (1, 2, 3)}


def prompt(key):
    return PROMPTS[key].read_text().strip()


def sample():
    train, top = load_split("train_oof")
    with (ROOT / "data/hybrid/llm_reviewer/train_oof.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        analysis = {int(r["row_index"]) for r in csv.DictReader(f) if r["pilot"] == "1"}
    # Also reserve the examples previously discussed individually in the training reports.
    analysis.update(
        [
            82,
            153,
            654,
            1234,
            2904,
            4072,
            6882,
            510,
            12111,
            7804,
            2920,
            15453,
            4880,
            2416,
            894,
            16774,
            10286,
            6833,
            18914,
            15956,
            18346,
            668,
            2655,
            5902,
            3671,
            15129,
            471,
        ]
    )
    analysis.update(
        [
            13638,
            2653,
            2464,
            8715,
            3731,
            10228,
            16739,
            2174,
            9695,
            14703,
            1683,
            12927,
            5506,
            1031,
            11129,
        ]
    )
    reserved = {train[i]["group_id"] for i in analysis}
    eligible = [i for i in top if train[i]["group_id"] not in reserved]
    ids = Random(62026).sample(eligible, 1000)
    return train, top, ids, reserved


def run(which, keys, items, phase, env, live, limit, cache):
    split = "train_oof" if which == "train" else which
    old = ROOT / f"data/hybrid/llm_reviewer/{split}.csv"
    jobs = [(k, prompt(k), r, phase) for r in items for k in keys]
    review_batch(
        jobs,
        DATA / f"{which}.csv",
        [old, *cache],
        env,
        live=live,
        workers=24,
        limit=limit,
    )


def pilot_stats(train, ids):
    with (DATA / "train.csv").open(encoding="utf-8", newline="") as f:
        answers = [
            dict(r, api_error="", cached="0")
            for r in csv.DictReader(f)
            if r["phase"] == "comparison"
        ]
    rows = [train[i] for i in ids]
    stats = {}
    for k in PROMPTS:
        subset = [r for r in answers if r["experiment"] == k]
        if sorted(int(r["row_index"]) for r in subset) != sorted(ids):
            raise ValueError("Incomplete fixed comparison")
        for r in subset:
            if (
                request_key(prompt(k), train[int(r["row_index"])])[0]
                != r["request_hash"]
            ):
                raise ValueError("Different prompt or input")
        stats[k] = measure(rows, subset)
        stats[k]["pooled"] = measure(train, subset)["gain"]
    best = max(PROMPTS, key=lambda k: (stats[k]["macro"], -stats[k]["cost"]))
    if stats[best]["macro"] <= stats["P01"]["macro"]:
        best = "P01"
    return stats, best


def report():
    train, top, ids, reserved = sample()
    stats, best = pilot_stats(train, ids)
    lines = [
        "# Choosing reviewer instructions",
        "",
        "R08 routed 3,835 chats. We drew 1,000 (seed 62026) after excluding the Stage 4 sample, individually discussed examples and their groups. P01 reproduces L03. P02 clarifies who proposes the price. P03 adds five synthetic examples. All runs use Qwen 3.7 Flash, no reasoning, temperature zero, 48 output tokens, the chat, candidate quotes and the ML prediction.",
        "",
        "| Prompt | Macro, % | "
        + " | ".join(VERTICALS)
        + " | Fixed | Harmed | Full Train Δ, pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base = stats["P01"]
    lines.append(
        "| ML | "
        + " | ".join(f"{v * 100:.2f}" for v in [base["base"], *base["verticals"][0]])
        + " | 0 | 0 | 0 |"
    )
    for k, s in stats.items():
        lines.append(
            f"| {k} | "
            + " | ".join(f"{v * 100:.2f}" for v in [s["macro"], *s["verticals"][1]])
            + f" | {s['fixed']} | {s['harmed']} | {s['pooled']:+.3f} |"
        )
    lines += [
        "",
        "| Prompt | Input | Output | ₽ | Total s | Mean s | P95 s | Invalid, % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in stats.items():
        lines.append(
            f"| {k} | {s['tokens_in']} | {s['tokens_out']} | {s['cost']:.4f} | {s['seconds']:.1f} | {s['mean']:.3f} | {s['p95']:.3f} | {100 * s['invalid'] / s['n']:.2f} |"
        )
    lines += [
        "",
        f"**{best}** leads by sample Macro-F1. Costs and latency include original cached calls. Invalid answers preserve ML.",
        "",
        "![Prompt comparison](results.png)",
    ]
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    fig = Figure(figsize=(11, 6.4), layout="constrained")
    fig.suptitle(
        "Qwen 3.7 Flash   /   1,000 high-risk chats Train OOF", weight="bold", size=16
    )
    for ax, metric, title in zip(
        fig.subplots(2, 2).flat,
        ["macro", "harmed", "tokens_in", "cost"],
        ["Macro-F1, %", "Fixed and harmed", "Input tokens", "Cost, ₽"],
    ):
        values = [s[metric] * (100 if metric == "macro" else 1) for s in stats.values()]
        bars = ax.bar(
            list(stats),
            values,
            width=0.55,
            color="#157e81" if metric != "harmed" else "#d76c46",
        )
        ax.bar_label(
            bars, fmt="%.2f" if metric in ("macro", "cost") else "%.0f", padding=3
        )
        if metric == "macro":
            ax.set_ylim(74, 79)
        else:
            ax.set_ylim(0, max(values) * 1.25)
        if metric == "harmed":
            ax.clear()
            for j, (key, label, col) in enumerate(
                [("fixed", "Fixed", "#157e81"), ("harmed", "Harmed", "#d76c46")]
            ):
                bars = ax.bar(
                    np.arange(3) + 0.34 * (j - 0.5),
                    [s[key] for s in stats.values()],
                    0.32,
                    color=col,
                    label=label,
                )
                ax.bar_label(bars, padding=2)
            ax.set_xticks(range(3), list(stats))
            ax.set_ylim(0, 200)
            ax.legend(frameon=False, ncol=2)
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "results.png", dpi=155)
    print(best, stats[best])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Estimate the P01 to P03 comparison or collect with --live",
    )
    parser.add_argument("--env", default=ROOT / ".env")
    parser.add_argument("--cache", type=Path, nargs="*", default=[])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=float, default=0.0)
    args = parser.parse_args()
    if args.collect:
        train, _, ids, _ = sample()
        run(
            "train",
            PROMPTS,
            [train[i] for i in ids],
            "comparison",
            args.env,
            args.live,
            args.limit,
            args.cache,
        )
    else:
        report()
