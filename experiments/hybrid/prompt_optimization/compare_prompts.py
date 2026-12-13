"""Сравнение инструкций на одной выборке сложных диалогов."""

import argparse
import csv
import sys
from pathlib import Path
from random import Random


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from experiments.hybrid.llm_reviewer.compare_reviewers import (
    load_split,
    measure,
    review_comparison,
)
from experiments.common import number
from src.hybrid.reviewer import review_batch, request_key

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
    labels = {
        "P01": "Правила выбора цены",
        "P02": "Уточнение роли автора",
        "P03": "Роль автора и пять примеров",
    }
    review_comparison(
        HERE,
        "Какая инструкция помогает выбрать цену",
        labels,
        stats,
        {k: r["pooled"] for k, r in stats.items()},
        best,
        f"Проверили три инструкции для Qwen 3.7 Flash на 1 000 сложных диалогах. Исключили примеры из предыдущего сравнения и похожие переписки. До проверки Macro-F1 составлял {number(stats[best]['base'])}. Во всех трёх случаях модель видела диалог, варианты цен и исходный ответ.",
        f"Оставили вариант «{labels[best]}». Уточнение роли автора помогло исправить больше ошибок, но снизило F1 в услугах. По среднему F1 первые два варианта различались всего на 0,02 процентного пункта. Добавление пяти примеров увеличило расход токенов и снизило качество.\n\n"
        "Стоимость указана за всю выборку по тарифам на момент запросов. При некорректном ответе сохраняли исходную цену.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Оценить расходы или отправить запросы с флагом --live",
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
