"""Run Stage 4 on stored scores. Offline estimation is the default."""

import argparse
import csv
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.classical_ml.candidates import load_chats
from src.data import read_predictions
from src.hybrid.reviewer import (
    MAX_OUTPUT,
    MODEL,
    PROMPTS,
    request_key,
    review_batch,
    validate_review,
)
from src.metrics import VERTICALS, stepik_score

DATA = ROOT / "data/hybrid/llm_reviewer"
ART = ROOT / "artifacts/hybrid/reviewer"
PROMPT = {
    k: (ROOT / f"prompts/hybrid/{v}.md").read_text().strip() for k, v in PROMPTS.items()
}
SEED, SIZE = 42, 1500
ROUTER, BUDGET = "R08", 20
DEFAULT_RATES = (3.2289543e-6, 1.39921353e-5)
FIELDS = (
    "split",
    "row_index",
    "chat_id",
    "vertical",
    "experiment",
    "pilot",
    "request_hash",
    "prediction",
    "target",
    "raw_response",
    "validated_prediction",
    "invalid_reason",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_rub",
    "cost_source",
    "latency_s",
    "response_id",
    "start_time",
    "end_time",
    "cached",
    "api_error",
)


def load_split(name):
    meta = json.loads((ROOT / "artifacts/classical_ml/manifest.json").read_text())
    source = meta["inputs"]["train" if name == "train_oof" else "val"]["path"]
    chats = load_chats(ROOT / source)
    rows = list(read_predictions(ROOT / meta["outputs"][name]["path"]))
    with (ROOT / f"data/hybrid/confidence_router/{name}.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        scores = list(csv.DictReader(f))
    for i, (r, s, c) in enumerate(zip(rows, scores, chats, strict=True)):
        if not (
            i == r["row_index"] == int(s["row_index"])
            and r["chat_id"] == s["chat_id"] == c.chat_id
            and r["vertical"] == s["vertical"] == c.vertical
            and r["target"] == c.target
        ):
            raise ValueError(f"Alignment mismatch at {name}:{i}")
        r["messages"] = c.messages
        r["split"] = name
    order = sorted(range(len(rows)), key=lambda i: -float(scores[i][ROUTER + "_score"]))
    return rows, order[: len(rows) * BUDGET // 100]


def plan():
    train, selected = load_split("train_oof")
    val, check = load_split("validation")
    first = Random(SEED).sample(selected, 300)
    used = set(first)
    sample = first + Random(4201).sample(
        [i for i in selected if i not in used], SIZE - len(first)
    )
    pilot_ids = set(sample)
    pilot = [(k, train[i], True) for i in sample for k in PROMPTS]
    rest = [train[i] for i in selected if i not in pilot_ids] + [val[i] for i in check]
    return train, val, sample, pilot, rest


def prepare(job):
    key, row, _ = job
    return request_key(PROMPT[key], row, key)


def run_jobs(jobs, sources, env, workers, limit, live):
    total = 0.0
    for split in ("train_oof", "validation"):
        batch = [
            (k, PROMPT[k], r, "pilot" if pilot else "more")
            for k, r, pilot in jobs
            if r["split"] == split
        ]
        if batch:
            total += review_batch(
                batch,
                DATA / (split + ".csv"),
                sources,
                env,
                live=live,
                workers=workers,
                limit=limit - total,
            )
    return total


def load_cache():
    cache = {}
    for split in ("train_oof", "validation"):
        path = DATA / (split + ".csv")
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (split, int(row["row_index"]), row["experiment"])
                if key in cache:
                    raise ValueError(f"Duplicate cached response: {key}")
                cache[key] = row
    return cache


def job_key(job):
    return job[1]["split"], job[1]["row_index"], job[0]


def score(rows, prices):
    chats = [
        dict(chat_id=i, vertical=r["vertical"], target=r["target"])
        for i, r in enumerate(rows)
    ]
    return stepik_score(chats, {i: {"target_price": p} for i, p in enumerate(prices)})


def measure(rows, reviews):
    base = [r["prediction"] for r in rows]
    prices, oracle = base.copy(), base.copy()
    fixed = harmed = still = invalid = 0
    positions = {r["row_index"]: i for i, r in enumerate(rows)}
    for item in reviews:
        i = positions[int(item["row_index"])]
        p = item["validated_prediction"]
        t = rows[i]["target"]
        prices[i], oracle[i] = p, t
        fixed += base[i] != t and p == t
        harmed += base[i] == t and p != t
        still += base[i] != t and p != t
        invalid += bool(item["invalid_reason"])
    baseline = score(rows, base)
    final = score(rows, prices)
    upper = score(rows, oracle)
    latencies = [float(r["latency_s"]) for r in reviews if r["latency_s"]]
    return dict(
        n=len(reviews),
        base=baseline["macro_f1"],
        macro=final["macro_f1"],
        oracle=upper["macro_f1"],
        verticals=[
            [s["by_vertical"][v]["f1"] for v in VERTICALS]
            for s in (baseline, final, upper)
        ],
        gain=100 * (final["macro_f1"] - baseline["macro_f1"]),
        fixed=fixed,
        harmed=harmed,
        still=still,
        invalid=invalid,
        api_errors=sum(bool(r["api_error"]) for r in reviews),
        tokens_in=sum(int(r["input_tokens"] or 0) for r in reviews),
        tokens_out=sum(int(r["output_tokens"] or 0) for r in reviews),
        cost=sum(float(r["cost_rub"]) for r in reviews),
        seconds=sum(latencies),
        mean=float(np.mean(latencies)),
        p95=float(np.percentile(latencies, 95)),
    )


def select(train, sample, pilot, cache):
    subset = [train[i] for i in sample]
    stats, pooled = {}, {}
    for key in PROMPTS:
        items = [cache[job_key(j)] for j in pilot if j[0] == key]
        stats[key] = measure(subset, items)
        overall = measure(train, items)
        pooled[key] = overall["gain"]
        stats[key]["oracle_pooled"] = 100 * (overall["oracle"] - overall["base"])
        print(key, "pooled delta", pooled[key], flush=True)
    # Full OOF delta is the primary objective. Break ties in favor of lower cost.
    winner = max(PROMPTS, key=lambda k: (pooled[k], -stats[k]["cost"]))
    return winner, stats, pooled


def quality(stats):
    rows = [
        "| Sample | ML | Reviewer | Δ, pp | Oracle | Oracle gain captured | Fixed | Harmed | Still Wrong | Invalid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in stats.items():
        realized = (s["macro"] - s["base"]) / (s["oracle"] - s["base"])
        rows.append(
            f"| {k} | {s['base']:.2%} | {s['macro']:.2%} | {s['gain']:+.2f} | {s['oracle']:.2%} | "
            f"{realized:.1%} | {s['fixed']} | {s['harmed']} | {s['still']} | {s['invalid']} ({s['invalid'] / s['n']:.2%}) |"
        )
    return "\n".join(rows)


def resources(stats):
    rows = [
        "| Sample | Rows | Input | Output | ₽ | ₽ / chat | Mean, s | P95, s | Total, s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in stats.items():
        rows.append(
            f"| {k} | {s['n']} | {s['tokens_in']} | {s['tokens_out']} | {s['cost']:.4f} | "
            f"{s['cost'] / s['n']:.6f} | {s['mean']:.3f} | {s['p95']:.3f} | {s['seconds']:.1f} |"
        )
    return "\n".join(rows)


def verticals(stats, full):
    rows = ["| Sample | " + " | ".join(VERTICALS) + " |", "|---|---:|---:|---:|---:|"]

    def add(k, values):
        rows.append("| " + k + " | " + " | ".join(f"{v:.2%}" for v in values) + " |")

    add("1500 · ML", stats["L01"]["verticals"][0])
    for key, s in stats.items():
        add("1500 · " + key, s["verticals"][1])
    for split, s in full.items():
        for label, values in zip(("ML", "Reviewer", "Oracle"), s["verticals"]):
            add(split + " · " + label, values)
    return "\n".join(rows)


def report(stats, pooled, winner, full, selected, cache):
    summary = {k + " · 1500": v for k, v in stats.items()} | full
    spent = sum(float(r["cost_rub"]) for r in cache.values() if r["cached"] == "0")
    types = Counter(
        (
            r["vertical"],
            "missed price"
            if r["validated_prediction"] == "NONE"
            else "false price"
            if r["target"] == "NONE"
            else "different quote",
        )
        for r in selected["validation"]
        if r["validated_prediction"] != r["target"]
    )
    errors = "\n".join(
        f"| {v} | {reason} | {n} |" for (v, reason), n in types.most_common()
    )
    cohort = [
        int(i)
        for split, i, k in cache
        if split == "train_oof" and k == winner and cache[split, i, k]["pilot"] == "1"
    ]
    train, top = load_split("train_oof")
    early = Random(SEED).sample(top, 300)
    comparisons = []
    for part in (early, [i for i in cohort if i not in set(early)], cohort):
        subset = [train[i] for i in part]
        for k in PROMPTS:
            items = [cache["train_oof", i, k] for i in part]
            m = measure(subset, items)
            comparisons.append(
                f"| {len(part)} | {k} | {m['base']:.2%} | {m['macro']:.2%} | {measure(train, items)['gain']:+.3f} | {m['fixed']} | {m['harmed']} |"
            )
    table = "\n".join(comparisons)
    doc = f"""# Reviewer selection

R08 routes the highest-risk 20%. The initial random sample of 300 (seed 42) was extended by 1,200 from the remaining rows (seed 4201), without looking at labels. L01 receives the conversation, L02 adds candidates, L03 adds the ML prediction too. We select **{winner}** by the change on the entire Train OOF when replacing only the 1,500 sampled predictions. The first two blocks show sensitivity to sample size. They are disjoint. The third block pools them.

| Rows | Input | ML | Reviewer | Full Train Δ (pp) | Fixed | Harmed |
|---|---|---:|---:|---:|---:|---:|
{table}

The early ranking reversed on expansion. A larger number of fixes can coincide with a loss when the reviewer also introduces more false prices. The Stepik metric weights verticals equally and excludes correct NONE from the numerator. The full Train figures below include the selection sample. Only the winner was evaluated on Validation.

{quality(summary)}

## F1 by vertical

{verticals(stats, full)}

## Usage

{resources(summary)}

Costs include reused responses at original prices. This run spent {spent:.4f} RUB for {sum(r["cached"] == "0" for r in cache.values())} new calls, including the additional L01 Train rows already processed when the design changed. Those extra rows are excluded from the three-way comparison. Invalid quotes keep ML. The cache matches the full model input and generation settings.

## Remaining errors among reviewed Validation rows

| Vertical | Error | Count |
|---|---|---:|
{errors}

A verbatim quote may still describe a seller price, a rejected amount or a fee. The next experiment tests filtering valid changes using grouped training data.

![Reviewer comparison](results.png)
"""
    (HERE / "report.md").write_text(doc)


def plot(stats, full, winner):
    fig = Figure(figsize=(13, 9.4), facecolor="white")
    ink, gray, teal, red, blue = "#15324b", "#4a6074", "#017466", "#b5472c", "#4269a6"
    val = full["validation"]
    fig.text(
        0.06,
        0.93,
        "Buyer price review with Qwen 3.7 Flash",
        weight="bold",
        size=22,
        color=ink,
    )
    fig.text(
        0.06,
        0.88,
        f"Validation   ·   {winner}   /   Macro-F1   {val['base']:.2%} → {val['macro']:.2%}"
        f"    /    Oracle   {val['oracle']:.2%}",
        color=gray,
        size=13,
    )
    for i, (title, names, values, colors, fmt) in enumerate(
        [
            (
                "Macro-F1 on 1,500 chats",
                ["ML", *PROMPTS],
                [stats[winner]["base"]] + [s["macro"] for s in stats.values()],
                [gray] + [teal if k == winner else blue for k in PROMPTS],
                ".2%",
            ),
            ("Fixed and harmed", list(PROMPTS), [], [], ".0f"),
            ("Input and output tokens", list(PROMPTS), [], [], ".0f"),
            (
                "Cost, ₽",
                list(PROMPTS),
                [s["cost"] for s in stats.values()],
                [teal if k == winner else blue for k in PROMPTS],
                ".3f",
            ),
        ]
    ):
        x0 = 0.085 + (i % 2) * 0.49
        y0 = 0.548 - (i // 2) * 0.36
        ax = fig.add_axes([x0, y0, 0.365, 0.215])
        ax.set_title(title, loc="left", size=14, weight="bold", color=ink, pad=14)
        x = np.arange(len(names))
        if i == 1:
            for j, (k, color, label) in enumerate(
                [("fixed", teal, "Fixed"), ("harmed", red, "Harmed")]
            ):
                bars = ax.bar(
                    x + (j - 0.5) * 0.33,
                    [s[k] for s in stats.values()],
                    width=0.32,
                    color=color,
                    label=label,
                )
                ax.bar_label(bars, padding=3, color=ink, size=11)
            ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=10)
            ax.set_ylim(
                0, max(max(s["fixed"], s["harmed"]) for s in stats.values()) * 1.35
            )
        elif i == 2:
            inputs = [s["tokens_in"] for s in stats.values()]
            outputs = [s["tokens_out"] for s in stats.values()]
            ax.bar(x, inputs, color=blue, width=0.56)
            bars = ax.bar(x, outputs, bottom=inputs, color=teal, width=0.56)
            ax.bar_label(
                bars,
                labels=[
                    f"{a:,} + {b:,}".replace(",", " ") for a, b in zip(inputs, outputs)
                ],
                padding=5,
                fontsize=10,
                color=ink,
            )
            ax.set_ylim(0, max(inputs) * 1.25)
        else:
            bars = ax.bar(x, values, width=0.56, color=colors)
            ax.bar_label(
                bars,
                labels=[format(v, fmt) for v in values],
                padding=4,
                color=ink,
                fontsize=11,
            )
            ax.set_ylim(0, max(values) * 1.2)
        ax.set_xticks(x, names)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=gray, labelsize=11)
    fig.text(
        0.06,
        0.09,
        "L01   Chat only                 L02   Chat and candidates                 L03   Chat, candidates and ML prediction",
        size=12,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.06,
        0.045,
        "Matched comparison on 1,500 routed Train OOF chats. Only the selected reviewer runs on Validation.",
        color=gray,
        size=11,
    )
    fig.savefig(HERE / "results.png", dpi=130)


def summarize(train, val, sample, pilot, rest, cache):
    winner, stats, pooled = select(train, sample, pilot, cache)
    jobs = pilot + [(winner, r, False) for r in rest]
    all_responses = cache
    cache = {job_key(j): cache[job_key(j)] for j in jobs}
    if len(cache) != len(jobs):
        raise ValueError("Unexpected or incomplete cache")
    for j in jobs:
        r = cache[job_key(j)]
        if (
            r["request_hash"] != prepare(j)[0]
            or r["target"] != j[1]["target"]
            or r["prediction"] != j[1]["prediction"]
            or r["chat_id"] != j[1]["chat_id"]
        ):
            raise ValueError("Stale cache entry")
        price, error = validate_review(
            r["raw_response"], j[1]["messages"], r["prediction"]
        )
        if price != r["validated_prediction"] or (
            not r["api_error"] and error != r["invalid_reason"]
        ):
            raise ValueError("Inconsistent validation")
    selected = {
        name: [
            r
            for r in cache.values()
            if r["split"] == name and r["experiment"] == winner
        ]
        for name in ("train_oof", "validation")
    }
    full = {
        name: measure(rows, selected[name])
        for name, rows in [("train_oof", train), ("validation", val)]
    }
    print("Winner", winner, "Validation Macro-F1", full["validation"]["macro"])
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "prompt.md").write_text(PROMPT[winner], encoding="utf-8")
    config = dict(
        experiment=winner,
        model=MODEL,
        provider="RouterAI",
        reasoning_enabled=False,
        temperature=0,
        max_tokens=MAX_OUTPUT,
        json_mode=True,
        router=ROUTER,
        mode="budget",
        budget=BUDGET / 100,
        seed=SEED,
        pilot_size=SIZE,
        selection="Train OOF Macro-F1 gain on pilot replacements, then lower RUB",
        prompt="prompt.md",
        prompt_sha256=sha256(PROMPT[winner].encode()).hexdigest(),
        fallback="original prediction",
        input=["dialogue", "candidates", "prediction"][: int(winner[-1])],
    )
    (ART / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    report(stats, pooled, winner, full, selected, all_responses)
    plot(stats, full, winner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Use RouterAI for missing responses"
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Read the two cached CSV files offline",
    )
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cache", type=Path, nargs="*", default=[])
    parser.add_argument("--limit", type=float, default=0.0)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    train, val, sample, pilot, rest = plan()
    cache = load_cache()
    if args.report_only:
        summarize(train, val, sample, pilot, rest, cache)
        return
    spent = run_jobs(pilot, args.cache, args.env, args.workers, args.limit, args.run)
    if not args.run:
        return
    cache = load_cache()
    winner, _, _ = select(train, sample, pilot, cache)
    print("Winner", winner, flush=True)
    if args.pilot_only:
        return
    run_jobs(
        [(winner, r, False) for r in rest],
        args.cache,
        args.env,
        args.workers,
        args.limit - spent,
        True,
    )
    summarize(train, val, sample, pilot, rest, load_cache())


if __name__ == "__main__":
    main()
