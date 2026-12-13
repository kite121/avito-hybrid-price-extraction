"""Paired, vertical-stratified comparison from aggregate sufficient statistics."""

import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parents[3]
datasets = json.loads((root / "data/summary/validation_pairs.json").read_text())
verticals = ["Goods", "Transport", "Realty", "Services"]

samples = 20000


def f1(counts):
    t, p, c, q, d = counts.T
    return np.column_stack((2 * c / (t + p), 2 * d / (t + q)))


def compare(histogram):
    rng = np.random.default_rng(42)
    observed = []
    bootstrap = []
    permuted = []
    for name in verticals:
        bins = [x for x in histogram if x["rows"][0][0] == name]
        assert all(len(x["rows"]) == 1 for x in bins)
        events = np.array([x["rows"][0][1:] for x in bins])
        counts = np.array([x["groups"] for x in bins])
        observed.append(f1(counts @ events)[0])
        draws = rng.multinomial(counts.sum(), counts / counts.sum(), size=samples)
        bootstrap.append(f1(draws @ events))
        swaps = rng.binomial(counts, 0.5, size=(samples, len(counts)))
        permuted.append(
            f1((counts - swaps) @ events + swaps @ events[:, [0, 3, 4, 1, 2]])
        )
    scores = np.vstack([observed, np.mean(observed, axis=0)])

    def delta(values):
        return 100 * np.diff(np.mean(values, axis=0), axis=1).ravel()

    diff = 100 * (scores[-1, 1] - scores[-1, 0])
    lo, hi = np.percentile(delta(bootstrap), [2.5, 97.5])
    p = (1 + np.sum(abs(delta(permuted)) >= abs(diff) - 1e-12)) / (1 + samples)
    print(f"Macro-F1 на проверочной выборке {scores[-1, 0]:.6%} -> {scores[-1, 1]:.6%}")
    print(
        f"Разница {diff:+.4f} п. п., 95%-й интервал [{lo:+.3f}, {hi:+.3f}] п. п., парный тест p={p:.4f}"
    )
    return scores


print("Сравнение классических моделей")
classical = compare(datasets["classical"])
scores = classical
fig, ax = plt.subplots(figsize=(11, 6.6))
labels = ["До доработки", "После доработки"]
colors = ["#b0c1d9", "#305795"]
for j, (color, label) in enumerate(zip(colors, labels)):
    ys = np.arange(5) + (j - 0.5) * 0.32
    bars = ax.barh(ys, scores[:, j] * 100, height=0.29, color=color, label=label)
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
ax.set_yticks(range(5), ["Товары", "Транспорт", "Недвижимость", "Услуги", "Macro-F1"])
ax.invert_yaxis()
ax.set_xlim(0, 104)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("F1 по точному совпадению цитаты, %")
ax.set_title(
    "Классическая модель на 3 621 проверочном диалоге",
    loc="left",
    pad=42,
    weight="bold",
)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
fig.tight_layout()
fig.savefig(Path(__file__).with_name("results.png"), dpi=160)
