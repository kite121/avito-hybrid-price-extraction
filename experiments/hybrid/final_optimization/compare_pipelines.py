"""Reconstruct the 20% comparison from saved Validation predictions."""

import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from experiments.statistical_analysis.statistical_tests import load, official, read
from experiments.common import number, write_report


def compare():
    y, v, _, pred = load("validation")
    names = ["Classical ML Baseline", "F00", "F01", "F02"]
    values = (
        np.array(
            [[*official(y, v, pred[k])[1], official(y, v, pred[k])[0]] for k in names]
        )
        * 100
    )
    labels = [
        "Исходная модель",
        "Улучшенная классическая модель",
        "Все замены Qwen",
        "Отбор замен с CatBoost",
    ]
    rows = []
    for i, (k, scores) in enumerate(zip(names, values, strict=True)):
        fixed = sum((pred[k] == y) & (pred["F00"] != y))
        harmed = sum((pred[k] != y) & (pred["F00"] == y))
        rows.append(
            [
                labels[i],
                *[number(v / 100) for v in scores],
                fixed if i else "—",
                harmed if i else "—",
            ]
        )
    audit = [
        r
        for r in read(ROOT / "data/hybrid/llm_reviewer/validation.csv")
        if r["experiment"] == "L03"
    ]

    def total(key):
        return sum(float(r[key]) for r in audit)

    write_report(
        HERE,
        "Что дала проверка 20% диалогов",
        "Сравнили четыре способа поиска цены на 3 621 диалоге. В двух последних вариантах Qwen проверяла одни и те же переписки. Исправленные и испорченные ответы считаем относительно улучшенной классической модели.",
        [
            "Способ",
            "Товары",
            "Транспорт",
            "Недвижимость",
            "Услуги",
            "Macro-F1",
            "Исправлено",
            "Испорчено",
        ],
        rows,
        f"Проверка {len(audit)} диалогов стоила {number(total('cost_rub'), '.2f')} ₽ по тарифам на момент запросов. Израсходовано {number(total('input_tokens'), ',.0f')} токенов на входе и {number(total('output_tokens'), ',.0f')} на выходе. Фильтр использует те же ответы без повторных запросов.\n\n"
        f"С отбором замен Macro-F1 вырос на {number(values[-1, -1] - values[1, -1], '.2f')} процентного пункта относительно классической модели и на {number(values[-1, -1] - values[2, -1], '.2f')} пункта относительно принятия всех замен. Больше всего выиграла недвижимость. В товарах качество немного снизилось. [Насколько надёжны различия](../../statistical_analysis/report.md).",
    )
    fig = Figure(figsize=(11, 5.3), layout="constrained")
    ax = fig.subplots()
    for j, (key, c) in enumerate(
        zip(
            ("Классическая модель", "Все замены Qwen", "Отбор замен с CatBoost"),
            ("#8da9c0", "#436386", "#007d70"),
        )
    ):
        bars = ax.bar(
            np.arange(5) + (j - 1) * 0.27, values[j + 1], 0.26, label=key, color=c
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    ax.set_xticks(
        range(5), ["Товары", "Транспорт", "Недвижимость", "Услуги", "Macro-F1"]
    )
    ax.set_ylim(0, 105)
    ax.set_ylabel("F1 по точной цитате, %")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.06), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Как проверка 20% диалогов повлияла на качество по категориям",
        weight="bold",
        size=16,
    )
    fig.savefig(HERE / "results.png", dpi=154)
    fig = Figure(figsize=(10.5, 4.7), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh(
        labels,
        values[:, -1],
        color=["#9baabb", "#6389a9", "#425d80", "#007d70"],
        height=0.58,
    )
    ax.bar_label(bars, fmt="%.3f%%", padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Macro-F1 (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "Итоговое качество на 3 621 проверочном диалоге", weight="bold", size=16
    )
    fig.savefig(ROOT / "artifacts/hybrid/final/results.png", dpi=154)


if __name__ == "__main__":
    compare()
