"""Compare routers on frozen Stage 0 predictions."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import write_csv, number, write_report
from src.classical_ml.training import without_matches
from src.classical_ml.candidates import load_chats, split_groups
from src.data import read_predictions
from src.hybrid.router import ErrorRouter, ROUTERS, error_features

DATA = ROOT / "data/hybrid/confidence_router"
MODEL = ROOT / "artifacts/hybrid/router"
STAGE0 = ROOT / "artifacts/classical_ml/manifest.json"
BUDGETS = (5, 10, 20, 30)
RANDOM = "Random"
ERRORS = ROOT / "experiments/classical_ml/error_analysis/errors.json"


def load_split(name, meta):
    info = meta["outputs"][name]
    chats = load_chats(
        ROOT / meta["inputs"]["train" if name == "train_oof" else "val"]["path"]
    )
    records, features = [], []
    for i, (row, chat) in enumerate(
        zip(read_predictions(ROOT / info["path"]), chats, strict=True)
    ):
        if (row["row_index"], row["chat_id"], row["vertical"], row["target"]) != (
            i,
            chat.chat_id,
            chat.vertical,
            chat.target,
        ):
            raise ValueError(f"Alignment mismatch at {name} row {i}")
        record = {
            k: row[k] for k in ("row_index", "chat_id", "fold", "group_id") if k in row
        }
        record["target"] = int(row["prediction"] != row["target"])
        records.append(record)
        features.append(error_features(row, chat.messages))
    return chats, records, features, np.array([r["target"] for r in records])


def grouped_oof(chats, records, x, y, meta):
    errors = json.loads(ERRORS.read_text())
    if [e["row_index"] for e in errors] != np.flatnonzero(y).tolist():
        raise ValueError("Stage 1 and Stage 0 disagree")
    groups = split_groups(chats)
    folds = np.array([r["fold"] for r in records])
    if set(folds) != set(range(4)) or not np.array_equal(
        groups, [r["group_id"] for r in records]
    ):
        raise ValueError("Stage 0 fold or group mismatch")
    scores = {key: np.full(len(y), np.nan) for key in ROUTERS}
    for fold in range(4):
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Group leakage")
        keep = without_matches([chats[i] for i in fit], [chats[i] for i in held])
        fit = fit[keep]
        sizes = meta["folds"][fold]
        if (len(fit), len(held)) != (sizes["fit"], sizes["held"]):
            raise ValueError("Stage 0 fold sizes differ")
        train, check = [x[i] for i in fit], [x[i] for i in held]
        for key in ROUTERS:
            scores[key][held] = ErrorRouter(key).fit(train, y[fit]).scores(check)
        print(f"OOF {fold + 1}/4, fit {len(fit)}, held {len(held)}", flush=True)
    return scores


def evaluate(y, scores, thresholds=None):
    sizes = np.array([len(y) * b // 100 for b in BUDGETS])
    prevalence = y.mean()
    metrics = {
        RANDOM: dict(
            pr=prevalence,
            ap=prevalence,
            roc=0.5,
            precision=np.full(4, prevalence),
            recall=sizes / len(y),
            hits=sizes * prevalence,
        )
    }
    for key, risk in scores.items():
        if not np.isfinite(risk).all():
            raise ValueError("Incomplete scores")
        p, r, _ = precision_recall_curve(y, risk)
        router = ErrorRouter(key)
        if thresholds is None:
            router.select_threshold(y, risk)
        else:
            router.review_threshold = thresholds[key]
        mask = router.review_mask(risk, mode="threshold")
        found = int(y[mask].sum())
        hits = np.array(
            [
                y[router.review_mask(risk, mode="budget", budget=b / 100)].sum()
                for b in BUDGETS
            ]
        )
        metrics[key] = dict(
            pr=auc(r, p),
            ap=average_precision_score(y, risk),
            roc=roc_auc_score(y, risk),
            precision=hits / sizes,
            recall=hits / y.sum(),
            hits=hits,
            cutoff=router.review_threshold,
            count=int(mask.sum()),
            found=found,
            p=found / max(1, mask.sum()),
            r=found / y.sum(),
            f1=2 * found / (mask.sum() + y.sum()),
        )
    return metrics


def export(name, records, x, scores, router):
    risk = scores[router.name]
    flags = {
        mode: router.review_mask(risk, mode=mode) for mode in ("threshold", "budget")
    }
    rows = [
        {
            **r,
            **f,
            **{k + "_score": float(s[i]) for k, s in scores.items()},
            **{"review_" + mode: int(mask[i]) for mode, mask in flags.items()},
        }
        for i, (r, f) in enumerate(zip(records, x, strict=True))
    ]
    write_csv(DATA / f"{name}.csv", rows, list(rows[0]))


def compare():
    meta = json.loads(STAGE0.read_text())
    chats, records, x, y = load_split("train_oof", meta)
    scores = grouped_oof(chats, records, x, y, meta)
    train = evaluate(y, scores)
    for k in ROUTERS:
        print(
            k,
            "F1",
            train[k]["f1"],
            "mean recall",
            train[k]["recall"].mean(),
            "PR",
            train[k]["pr"],
        )
    winner = max(ROUTERS, key=lambda k: train[k]["f1"] + train[k]["recall"].mean())
    print("Train OOF winner", winner, flush=True)
    _, val_records, val_x, val_y = load_split("validation", meta)
    val_scores = {}
    for key in ROUTERS:
        router = ErrorRouter(key).fit(x, y)
        val_scores[key] = router.scores(val_x)
        if key == winner:
            router.review_threshold = train[key]["cutoff"]
            router.save(
                MODEL,
                x,
                train_rows=len(y),
                errors=int(y.sum()),
                budgets_percent=BUDGETS,
                selection="equal weight: OOF error F1 and mean error recall at four budgets",
                threshold_selection="max Train OOF error F1",
                target="prediction != target",
                error_f1=float(train[key]["f1"]),
                mean_recall=float(train[key]["recall"].mean()),
            )
            np.testing.assert_allclose(
                ErrorRouter.load(MODEL).scores(val_x),
                val_scores[key],
                atol=1e-12,
                rtol=0,
            )
    saved = ErrorRouter.load(MODEL)
    export("train_oof", records, x, scores, saved)
    export("validation", val_records, val_x, val_scores, saved)
    print("Exported results", flush=True)


def read_results(name, thresholds=None):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    y = np.array([int(r["target"]) for r in rows])
    scores = {k: np.array([float(r[k + "_score"]) for r in rows]) for k in ROUTERS}
    return y, evaluate(y, scores, thresholds)


LABELS = {
    "R01": "Правила по оценкам цен",
    "R02": "Логистическая регрессия",
    "R03": "CatBoost",
    "R04": "CatBoost и соседние реплики",
    "R05": "Контекст и полнота цитат",
    "R06": "Отдельные модели для цены и NONE",
    "R07": "Попарное ранжирование",
    "R08": "CatBoost с учётом конкурирующих сумм",
    "R09": "CatBoost со всеми признаками",
}


def report(train, val, winner):
    y, metrics = val
    chosen = metrics[winner.name]
    i = BUDGETS.index(20)
    rows = []
    for k, label in LABELS.items():
        m = train[1][k]
        rows.append(
            [
                label,
                number(m["f1"]),
                number(m["recall"].mean()),
                number(m["pr"], ".3f"),
                number(m["roc"], ".3f"),
                int(metrics[k]["hits"][i]),
            ]
        )
    write_report(
        HERE,
        "Какие диалоги отправлять на проверку",
        "Сравнили способы оценки риска ошибки. На обучающих данных одинаково учитывали два показателя — F1 обнаружения ошибок при выбранном пороге и среднюю долю найденных ошибок при проверке 5%, 10%, 20% и 30% диалогов. Последний столбец показывает результат на отдельной проверочной выборке.",
        [
            "Способ",
            "F1 ошибок",
            "Средняя доля найденных ошибок",
            "PR-AUC",
            "ROC-AUC",
            "Найдено при проверке 20%",
        ],
        rows,
        f"Выбрали **{LABELS[winner.name]}**. Среди {len(y) // 5} выбранных диалогов оказалось {chosen['hits'][i]} из {int(y.sum())} ошибок. При случайном выборе ожидается около {metrics[RANDOM]['hits'][i]:.0f}.\n\n"
        "Самый полезный признак — насколько сильно расходятся оценки моделей. Важны и случаи, когда несколько цен выглядят одинаково убедительно. Оценка риска задаёт порядок проверки диалогов.",
    )


def plot(train, val, winner):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.3), layout="constrained")
    bars = a.barh(
        list(LABELS.values()),
        [100 * train[1][k]["recall"].mean() for k in LABELS],
        color=["#007d70" if k == winner.name else "#446892" for k in LABELS],
    )
    a.bar_label(bars, fmt="%.1f%%", padding=3)
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.set_xticks([])
    a.set_title("Средняя доля найденных ошибок при обучении", pad=15)
    for key, label, color in [
        (winner.name, "Отбор по риску", "#007d70"),
        (RANDOM, "Случайный выбор в среднем", "#788fa8"),
    ]:
        b.plot(BUDGETS, val[1][key]["hits"], "o-", label=label, color=color)
    b.set_xticks(BUDGETS)
    b.set_ylim(0, val[0].sum() + 5)
    b.set_xlabel("Доля проверенных диалогов, %")
    b.set_title("Число ошибок в отобранных диалогах при проверке", pad=15)
    b.legend(frameon=False)
    for ax in [a, b]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(HERE / "results.png", dpi=150)
    plt.close(fig)


def summarize():
    train = read_results("train_oof")
    val = read_results("validation", {k: train[1][k]["cutoff"] for k in ROUTERS})
    winner = ErrorRouter.load(MODEL)
    report(train, val, winner)
    plot(train, val, winner)


if __name__ == "__main__":
    with threadpool_limits(1, user_api="blas"):
        compare()
    summarize()
