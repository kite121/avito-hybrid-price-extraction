"""Paired inference from saved predictions only. Run from any working directory."""

import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.classical_ml.candidates import load_chats, split_groups
from src.metrics import VERTICALS, stepik_score

SEED, N, ALPHA = 42, 10_000, 0.05
DATA = ROOT / "data"
OUTPUT = DATA / "statistical_analysis/results.csv"
PAIRS = {
    "S01": ("Classical ML Baseline", "F00", "Classical optimization"),
    "S02": ("F00", "F01", "Add Reviewer"),
    "S03": ("F01", "F02", "Add Acceptance"),
    "S04": ("F00", "F02", "Final vs Optimized Classical ML"),
    "S05": ("Classical ML Baseline", "F02", "Final vs Classical ML Baseline"),
}
MISSING = {k: "No paired Classical ML Baseline on Train." for k in ("S01", "S05")}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(split):
    """Align on row index, verifying IDs and labels even when IDs repeat."""
    val = split == "validation"
    source = "original/val.csv" if val else "created/train_clean.csv"
    chats = load_chats(DATA / source)
    groups = split_groups(chats)
    rows = read(DATA / f"classical_ml/{split}.csv")
    for i, (row, chat) in enumerate(zip(rows, chats, strict=True)):
        if (int(row["row_index"]), row["chat_id"], row["vertical"], row["target"]) != (
            i,
            chat.chat_id,
            chat.vertical,
            chat.target,
        ):
            raise ValueError(f"Classical ML mismatch on {split} row {i}")
        if not val and int(row["group_id"]) != groups[i]:
            raise ValueError("Stage 0 group mismatch")

    def index(records, keys=("chat_id", "vertical", "prediction", "target")):
        result = {}
        for r in records:
            i = int(r["row_index"])
            if (
                not 0 <= i < len(rows)
                or i in result
                or any(r[k] != rows[i][k] for k in keys)
            ):
                raise ValueError(f"Unmatched or duplicate {split} row {i}")
            result[i] = r
        return result

    base = np.array([r["prediction"] for r in rows], dtype=object)
    target = np.array([r["target"] for r in rows], dtype=object)
    pred = {"F00": base}
    hybrid = DATA / "hybrid"
    risk = index(
        read(hybrid / f"confidence_router/{split}.csv"), ("chat_id", "vertical")
    )
    if len(risk) != len(rows):
        raise ValueError("Missing router scores")
    order = sorted(range(len(rows)), key=lambda i: -float(risk[i]["R08_score"]))
    top = set(order[: len(rows) // 5])
    original = index(
        r
        for r in read(hybrid / f"llm_reviewer/{split}.csv")
        if r["experiment"] == "L03"
    )
    if set(original) != top:
        raise ValueError("Incomplete 20% batch")
    pred["F01"] = base.copy()
    for i, r in original.items():
        pred["F01"][i] = r["validated_prediction"]
    # Acceptance CSV target is a binary classification label, not a price.
    decisions = index(
        read(hybrid / f"correction_acceptance/{split}.csv"),
        ("chat_id", "vertical", "prediction"),
    )
    if set(decisions) != set(np.flatnonzero(pred["F01"] != base)):
        raise ValueError("Missing decisions for changed quotes")
    pred["F02"] = base.copy()
    for i, d in decisions.items():
        if d["llm_prediction"] != pred["F01"][i] or (
            not val and d["fold"] != rows[i]["fold"]
        ):
            raise ValueError("Acceptance input or fold mismatch")
        if int(d["A04_accept"]):
            pred["F02"][i] = d["llm_prediction"]
    if val:
        ref = read(DATA / "classical_ml/benchmark.csv")
        if [r["chat_id"] for r in ref] != [c.chat_id for c in chats]:
            raise ValueError("Classical ML Baseline order mismatch")
        pred["Classical ML Baseline"] = np.array(
            [r["target_price"] for r in ref], dtype=object
        )
    vertical = np.array([VERTICALS.index(c.vertical) for c in chats])
    return target, vertical, np.unique(groups, return_inverse=True)[1], pred


def official(y, v, p):
    """Use row keys to prevent overwriting duplicate chat IDs."""
    chats = [
        dict(chat_id=i, target=t, vertical=VERTICALS[k])
        for i, (t, k) in enumerate(zip(y, v))
    ]
    score = stepik_score(chats, {i: {"target_price": q} for i, q in enumerate(p)})
    return score["macro_f1"], np.array(
        [score["by_vertical"][k]["f1"] for k in VERTICALS]
    )


def macro(counts):
    """Batch form of stepik_score using the additive counts (2C, P+T)."""
    num, den = counts[..., 0], counts[..., 1]
    return np.divide(
        num, den, out=np.zeros_like(num, dtype=float), where=den != 0
    ).mean(axis=-1)


def contributions(y, v, group, predictions):
    totals = np.zeros(
        (group.max() + 1, len(predictions), len(VERTICALS), 2), dtype=np.int64
    )
    for j, p in enumerate(predictions):
        np.add.at(totals[:, j, :, 0], (group, v), 2 * ((p == y) & (p != "NONE")))
        np.add.at(
            totals[:, j, :, 1], (group, v), (p != "NONE").astype(int) + (y != "NONE")
        )
    return totals


def bootstrap(rng, y, v, group, predictions, totals):
    """Sample intact groups with replacement within vertical composition strata."""
    composition = np.zeros((len(totals), len(VERTICALS)), dtype=int)
    np.add.at(composition, (group, v), 1)
    draws = np.zeros((N, *totals.shape[1:]), dtype=np.int64)
    # Equal contribution vectors can be sampled as one multinomial category.
    first = np.zeros(len(totals), dtype=int)
    for shape in np.unique(composition, axis=0):
        ids = np.flatnonzero((composition == shape).all(axis=1))
        vectors = totals[ids].reshape(len(ids), -1)
        patterns, representatives, freq = np.unique(
            vectors, axis=0, return_index=True, return_counts=True
        )
        weights = rng.multinomial(len(ids), freq / len(ids), size=N)
        draws += (weights @ patterns).reshape(draws.shape)
        first[ids[representatives]] = weights[0]
    scores = macro(draws)
    # Expand one equivalent draw and check the batched calculation against the project metric.
    ix = np.repeat(np.arange(len(y)), first[group])
    np.testing.assert_array_equal(np.bincount(v[ix]), np.bincount(v))
    np.testing.assert_allclose(
        scores[0],
        [official(y[ix], v[ix], p[ix])[0] for p in predictions],
        rtol=0,
        atol=1e-14,
    )
    return scores


def permutation(rng, y, v, group, a, b, ca, cb, observed):
    """Swap model labels jointly within each group. Zero changes need no coin flip."""
    delta = cb - ca
    active = np.flatnonzero(delta.any(axis=(1, 2)))
    flips = rng.integers(0, 2, size=(N, len(active)), dtype=np.int8)
    shift = (flips @ delta[active].reshape(len(active), 2 * len(VERTICALS))).reshape(
        N, -1, 2
    )
    simulated = macro(cb.sum(axis=0) - shift) - macro(ca.sum(axis=0) + shift)
    swap = np.zeros(len(ca), dtype=bool)
    swap[active] = flips[0]
    check = (
        official(y, v, np.where(swap[group], a, b))[0]
        - official(y, v, np.where(swap[group], b, a))[0]
    )
    np.testing.assert_allclose(simulated[0], check, rtol=0, atol=1e-14)
    extreme = np.count_nonzero(np.abs(simulated) >= abs(observed) - 1e-14)
    return (extreme + 1) / (N + 1)


def mcnemar(y, a, b, group):
    correct_a, correct_b = a == y, b == y
    fixed = int((~correct_a & correct_b).sum())
    harmed = int((correct_a & ~correct_b).sum())
    discordant = group[correct_a != correct_b]
    if len(discordant) != len(set(discordant)):
        raise ValueError(
            "Exact row-level McNemar would count dependent discordances twice"
        )
    p = (
        binomtest(fixed, fixed + harmed, 0.5, alternative="two-sided").pvalue
        if fixed + harmed
        else 1.0
    )
    return dict(
        fixed=fixed,
        harmed=harmed,
        both_correct=int((correct_a & correct_b).sum()),
        both_wrong=int((~correct_a & ~correct_b).sum()),
        mcnemar_p=p,
    )


def holm(rows, name):
    """Step-down adjustment across available hypotheses in one test family."""
    ordered = sorted(rows, key=lambda r: r[name + "_p"])
    largest = 0.0
    for i, row in enumerate(ordered):
        largest = max(largest, (len(ordered) - i) * row[name + "_p"])
        row[name + "_p_holm"] = min(1.0, largest)


def analyze():
    streams = iter(np.random.SeedSequence(SEED).spawn(2 * (1 + len(PAIRS))))
    rows, distributions = [], {}
    for split in ("validation", "train_oof"):
        y, v, group, pred = load(split)
        names = list(pred)
        values = list(pred.values())
        observed = {k: official(y, v, p) for k, p in pred.items()}
        totals = contributions(y, v, group, values)
        np.testing.assert_allclose(
            macro(totals.sum(axis=0)),
            [observed[k][0] for k in names],
            rtol=0,
            atol=1e-14,
        )
        boot = bootstrap(
            np.random.default_rng(next(streams)), y, v, group, values, totals
        )
        for key, (a, b, _) in PAIRS.items():
            rng = np.random.default_rng(next(streams))
            row = dict(
                split=split,
                comparison=key,
                model_a=a,
                model_b=b,
                status="available",
                reason="",
            )
            rows.append(row)
            if a not in pred or b not in pred:
                row.update(status="unavailable", reason=MISSING[key])
                continue
            ia, ib = names.index(a), names.index(b)
            ma, va = observed[a]
            mb, vb = observed[b]
            improvement = mb - ma
            samples = boot[:, ib] - boot[:, ia]
            distributions[split, key] = samples
            low, high = np.quantile(samples, [ALPHA / 2, 1 - ALPHA / 2])
            p = permutation(
                rng,
                y,
                v,
                group,
                pred[a],
                pred[b],
                totals[:, ia],
                totals[:, ib],
                improvement,
            )
            row.update(
                n_dialogues=len(y),
                n_groups=len(totals),
                macro_f1_a=ma,
                macro_f1_b=mb,
                delta_macro_f1=improvement,
                delta_pp=100 * improvement,
                relative_improvement_pct=100 * improvement / ma,
                **{
                    f"delta_{k.lower()}_pp": 100 * d for k, d in zip(VERTICALS, vb - va)
                },
                ci_low_pp=100 * low,
                ci_high_pp=100 * high,
                permutation_p=p,
                **mcnemar(y, pred[a], pred[b], group),
            )
    available = [r for r in rows if r["status"] == "available"]
    holm(available, "permutation")
    holm(available, "mcnemar")
    for r in available:
        r.update(
            positive=bool(r["delta_pp"] > 0),
            significant=r["permutation_p_holm"] < ALPHA,
            significant_improvement=bool(
                r["delta_pp"] > 0 and r["permutation_p_holm"] < ALPHA
            ),
            mcnemar_significant=r["mcnemar_p_holm"] < ALPHA,
        )
    return rows, distributions


def save(rows):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ptext(value):
    return f"{value:.2e}" if value < 0.0001 else f"{value:.5f}"


def summarize(rows):
    available = [r for r in rows if r["status"] == "available"]
    lines = [
        "# Paired comparisons for Hybrid 20%",
        "",
        "F00 is Optimized Classical ML. F01 takes all valid reviewer corrections. F02 is the Final Hybrid Pipeline with A04. Both use the same top 20% of R08 scores and P01.",
        "",
        "Each draw preserves conversation groups and vertical composition. We used 10,000 paired bootstrap draws for pointwise 95% intervals and 10,000 two-sided paired group swaps for Macro-F1 (seed 42). Exact McNemar tests use changes in correctness including NONE. Holm adjustment covers all eight available comparisons separately for each test type. This is an exploratory summary of the retained comparisons after model selection.",
        "",
        "| Split | Comparison | Δ pp | 95% CI | Fixed | Harmed | Permutation p | Holm p | McNemar Holm p |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in available:
        lines.append(
            f"| {r['split']} | {r['model_a']} → {r['model_b']} | {r['delta_pp']:+.3f} | [{r['ci_low_pp']:+.3f}, {r['ci_high_pp']:+.3f}] | {r['fixed']} | {r['harmed']} | {ptext(r['permutation_p'])} | {ptext(r['permutation_p_holm'])} | {ptext(r['mcnemar_p_holm'])} |"
        )
    lines.extend(
        [
            "",
            "The historical baseline has no matching Train OOF predictions. Train uses all grouped out-of-fold predictions, including the reviewer pilot. Stage 5 reports a different subset that excludes pilot groups. Validation informed policy selection. These intervals condition on the saved predictions and do not account for that selection or for retraining and provider variability.",
            "",
            "[Aggregate results](../../data/statistical_analysis/results.csv)",
            "",
            "![Paired differences](results.png)",
        ]
    )
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    fig = Figure(figsize=(10.5, 5.3), layout="constrained")
    ax = fig.subplots()
    for i, r in enumerate(available):
        color = "#0b766b" if r["split"] == "validation" else "#42688b"
        ax.plot([r["ci_low_pp"], r["ci_high_pp"]], [i, i], color=color, lw=2)
        ax.scatter(r["delta_pp"], i, color=color, s=46)
        ax.text(
            1.02,
            i,
            f"{r['delta_pp']:+.3f} pp",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
        )
    ax.axvline(0, color="#8799a6", ls="--", lw=1)
    ax.set_yticks(
        range(len(available)),
        [
            ("Validation" if r["split"] == "validation" else "Train OOF")
            + "   ·   "
            + PAIRS[r["comparison"]][2]
            for r in available
        ],
    )
    ax.set_ylim(len(available) - 0.4, -0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Change in Macro-F1 (percentage points)")
    fig.suptitle(
        "Hybrid 20%   /   Paired differences and 95% bootstrap intervals",
        weight="bold",
        size=15,
    )
    fig.savefig(HERE / "results.png", dpi=150)


if __name__ == "__main__":
    rows, _ = analyze()
    save(rows)
    summarize(rows)
