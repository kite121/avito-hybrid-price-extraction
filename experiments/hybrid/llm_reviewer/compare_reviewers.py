"""Сравнение способов проверки цены. По умолчанию скрипт только оценивает расходы."""

import argparse
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import number, write_report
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


def review_comparison(folder, title, labels, stats, pooled, winner, intro, summary):
    rows = []
    for k, label in labels.items():
        m = stats[k]
        rows.append(
            [
                label,
                number(m["macro"]),
                m["fixed"],
                m["harmed"],
                m["invalid"],
                number(pooled[k], "+.3f"),
                number(m["cost"], ".3f"),
            ]
        )
    write_report(
        folder,
        title,
        intro,
        [
            "Вариант",
            "Macro-F1",
            "Исправлено",
            "Испорчено",
            "Некорректных ответов",
            "Прирост на всей обучающей выборке, п. п.",
            "Стоимость, ₽",
        ],
        rows,
        summary,
    )
    fig = Figure(figsize=(13, 6.4), layout="constrained")
    panels = [
        ("Качество на выбранных диалогах", ["macro"], ["Macro-F1"]),
        ("Изменения ответов", ["fixed", "harmed"], ["Исправлено", "Испорчено"]),
        ("Расход токенов", ["tokens_in", "tokens_out"], ["Запросы", "Ответы"]),
        ("Стоимость проверки, ₽", ["cost"], ["Стоимость"]),
    ]
    for ax, (caption, keys, legends) in zip(fig.subplots(2, 2).flat, panels):
        for j, key in enumerate(keys):
            vals = [stats[k][key] for k in labels]
            fmt = {"macro": ".2%", "cost": ".2f"}.get(key, ",d")
            colors = (
                ["#007d70" if k == winner else "#42688b" for k in labels]
                if len(keys) == 1
                else ["#007d70", "#b24b2a"][j]
            )
            y = np.arange(len(labels)) + (j - (len(keys) - 1) / 2) * 0.34
            bars = ax.barh(
                y,
                vals,
                height=0.30 if len(keys) > 1 else 0.5,
                color=colors,
                label=legends[j],
            )
            ax.bar_label(
                bars, labels=[number(v, fmt) for v in vals], padding=4, fontsize=9
            )
        ax.set_yticks(range(len(labels)), list(labels.values()), fontsize=9)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(x=0.29)
        ax.set_title(caption, loc="left", weight="bold")
        if len(keys) > 1:
            ax.legend(
                frameon=False,
                ncol=2,
                loc="upper center",
                bbox_to_anchor=(0.5, 0),
                fontsize=9,
            )
    fig.suptitle(title, weight="bold", size=15)
    fig.savefig(folder / "results.png", dpi=150)


def report(stats, pooled, winner, full):
    labels = {
        "L01": "Только диалог",
        "L02": "Диалог и варианты цен",
        "L03": "Диалог, варианты цен и исходный ответ",
    }
    v = full["validation"]
    review_comparison(
        HERE,
        "Что показать Qwen 3.7 Flash при проверке цены",
        labels,
        stats,
        pooled,
        winner,
        f"Из 20% диалогов с наибольшим риском ошибки случайно выбрали 1 500. На них классическая модель получила {number(stats[winner]['base'])} Macro-F1. Сравнили три способа передать информацию. Если ответ нарушал формат или цитаты не было у покупателя, сохраняли исходный ответ.",
        f"На первых 300 диалогах лидировал вариант без подсказок. После расширения выборки лучший вариант — **{labels[winner].lower()}**. Только он повысил Macro-F1 на всей обучающей выборке, где остальные ответы оставили без изменений.\n\n"
        f"На проверочной выборке число исправленных ошибок составило {v['fixed']}. При этом Qwen испортила {v['harmed']} верных ответов. Macro-F1 вырос с {number(v['base'])} до {number(v['macro'])}. При безошибочной проверке тех же диалогов можно было бы получить {number(v['oracle'])}.\n\n"
        "Даже точная цитата может быть суммой доставки или повтором цены продавца. Поэтому отдельно проверили, [какие замены стоит принимать](../correction_acceptance/report.md).",
    )


def summarize(train, val, sample, pilot, rest, cache):
    winner, stats, pooled = select(train, sample, pilot, cache)
    jobs = pilot + [(winner, r, False) for r in rest]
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
    report(stats, pooled, winner, full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Запросить недостающие ответы через RouterAI"
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Построить отчёт по сохранённым ответам без запросов к API",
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
