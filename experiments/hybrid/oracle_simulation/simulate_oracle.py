"""Evaluate ideal corrections on cached Train OOF and Validation scores only."""

import csv
import json
import sys
from math import isfinite
from pathlib import Path
from random import Random

from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import number, write_report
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


def report(train, val, best, router):
    rows = []
    for b in BUDGETS:
        point = val["Router"][b]
        random = val["Random"][b]
        rows.append(
            [
                f"{b}%",
                point["calls"],
                point["fixed"],
                random["fixed"],
                number(point["macro"]),
                number(random["macro"]),
                number(point["gain"], "+.2f"),
            ]
        )
    current = val["Router"][REVIEW_BUDGET]
    more = val["Router"][30]
    write_report(
        HERE,
        "Сколько диалогов стоит перепроверять",
        "Представим, что проверяющий всегда исправляет ошибку и никогда не меняет верный ответ. Чтобы оценить предел качества, мы подставили эталонные ответы в выбранные диалоги. Для сравнения повторили расчёт со случайным отбором.",
        [
            "Доля",
            "Диалоги",
            "Найдено по риску",
            "Найдено случайно",
            "Macro-F1 по риску",
            "Macro-F1 случайно",
            "Прирост по риску, п. п.",
        ],
        rows,
        f"На обучающих данных максимальный прирост на 100 проверок дала доля {best}%. Для большего охвата выбрали {REVIEW_BUDGET}%. На проверочной выборке это охватывает {number(current['recall'])} ошибок. Увеличение доли до 30% потребовало бы ещё {more['calls'] - current['calls']} проверки и позволило бы найти ещё {more['fixed'] - current['fixed']} ошибок.\n\n"
        "В таблице приведён теоретический предел на проверочной выборке. [Фактическое качество после проверки](../final_optimization/report.md).",
    )


def plot(train, val, budget, router):
    fig = Figure(figsize=(12, 4.8), layout="constrained")
    for ax, data, title in zip(
        fig.subplots(1, 2), (train, val), ("Обучающая выборка", "Проверочная выборка")
    ):
        for method, label, color in [
            ("Router", "По риску ошибки", "#007d70"),
            ("Random", "Случайный выбор", "#48729d"),
        ]:
            ax.plot(
                BUDGETS,
                [data[method][b]["macro"] * 100 for b in BUDGETS],
                "o-",
                label=label,
                color=color,
            )
        ax.axvline(budget, ls="--", color="#aaaaaa", zorder=0)
        ax.set_xticks(BUDGETS)
        ax.set_xlabel("Доля проверенных диалогов, %")
        ax.set_ylabel("Macro-F1, %")
        ax.set_ylim(83, 101)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.suptitle("Как меняется качество при безошибочной проверке", weight="bold")
    fig.savefig(HERE / "results.png", dpi=150)


if __name__ == "__main__":
    config = json.loads((ROOT / "artifacts/hybrid/router/config.json").read_text())
    router = config["router"]
    train = simulate("train_oof", router)
    best = recommend(train)
    print(f"Peak efficiency on Train OOF: {best}%. Working budget: {REVIEW_BUDGET}%")
    val = simulate("validation", router)
    report(train, val, best, router)
    plot(train, val, REVIEW_BUDGET, router)
