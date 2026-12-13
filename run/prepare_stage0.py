"""Export grouped predictions and full-split metrics for downstream experiments."""

import csv, json, sys, joblib
from pathlib import Path
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.classical_ml import training, model
from src.classical_ml.candidates import load_chats
from src.metrics import _row_metrics
from final import submit
from matplotlib.figure import Figure

ART = ROOT / "artifacts/classical_ml"
DATA = ROOT / "data/classical_ml"


def write(name, chats, records):
    path = DATA / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        for i, (c, r) in enumerate(zip(chats, records, strict=True)):
            if (r["row_index"], r["chat_id"], r["vertical"]) != (
                i,
                c.chat_id,
                c.vertical,
            ):
                raise ValueError("Prediction alignment error")
            row = {k: v for k, v in r.items() if k != "messages"}
            if name != "test":
                row["target"] = c.target
            for key in ("quotes", "candidates"):
                row[key] = json.dumps(
                    row[key], ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
            if not i:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
    return dict(
        rows=len(records),
        path=str(path.relative_to(ROOT)),
        sha256=sha256(path.read_bytes()).hexdigest(),
    )


def export(train, val, test, oof, pred, answers):
    DATA.mkdir(parents=True, exist_ok=True)
    file = ART / "manifest.json"
    meta = json.loads(file.read_text())
    meta["outputs"] = {
        name: write(name, cs, rs)
        for name, cs, rs in [
            ("train_oof", train, oof),
            ("validation", val, pred),
            ("test", test, answers),
        ]
    }
    meta["metrics"] = {
        k: _row_metrics(cs, [r["prediction"] for r in rs])
        for k, cs, rs in [("train_oof", train, oof), ("validation", val, pred)]
    }
    meta["baseline_macro_f1"] = 0.8449201469175363
    submit(test, [r["prediction"] for r in answers], ART / "answer.csv")
    file.write_text(json.dumps(meta, indent=2) + "\n")
    plot(meta)
    print([x["macro_f1"] for x in meta["metrics"].values()])


def plot(meta):
    fig = Figure(figsize=(9, 4.4), layout="constrained")
    ax = fig.subplots()
    for j, (name, y) in enumerate(
        [
            ("Исходная модель", meta["baseline_macro_f1"]),
            ("До доработки", 0.8587691835561699),
            ("После доработки", meta["metrics"]["validation"]["macro_f1"]),
        ]
    ):
        ax.barh(
            [name], [y * 100], color=["#96a5b3", "#345594", "#00766f"][j], height=0.62
        )
        ax.text(y * 100 + 1, j, f"{y:.3%}", va="center")
    ax.set_xlim(0, 100)
    ax.spines[:].set_visible(False)
    ax.set_title(
        "Поиск цены на проверочной выборке · Macro-F1", loc="left", weight="bold"
    )
    fig.savefig(ART / "results.png", dpi=150)


if __name__ == "__main__":
    conf = json.loads((ART / "config.json").read_text())
    meta = json.loads((ART / "manifest.json").read_text())
    val, test = [load_chats(ROOT / f"data/original/{s}.csv") for s in ("val", "test")]
    train = training.clean_train(
        ROOT / "data/original/train.csv", val, conf["training_data_sha256"]
    )
    import io

    records = training.read_rows(ROOT / "data/original/train.csv")
    from collections import Counter

    needed = Counter(
        (c.chat_id, c.vertical, c.target, json.dumps(c.messages, ensure_ascii=False))
        for c in train
    )
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=records[0].keys())
    writer.writeheader()
    for r in records:
        key = (
            r["chat_id"],
            r["vertical"],
            r["target"],
            json.dumps(json.loads(r["payload"]), ensure_ascii=False),
        )
        if needed[key]:
            writer.writerow(r)
            needed[key] -= 1
    clean = ROOT / "data/created/train_clean.csv"
    if sha256(out.getvalue().encode()).hexdigest() != conf["training_data_sha256"]:
        raise ValueError("Split mismatch")
    clean.parent.mkdir(parents=True, exist_ok=True)
    if not clean.exists():
        clean.write_bytes(out.getvalue().encode())
    work = (
        ROOT / ".cache" / sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()
    )
    fit = ART / "model.joblib"
    if not fit.exists():
        if (work / "classical.joblib").exists():
            fit.hardlink_to(work / "classical.joblib")
        else:
            model.save_model(model.fit(train, conf), fit)
    trained = joblib.load(fit)
    export(
        train,
        val,
        test,
        training.oof_predictions(train, conf, meta, work),
        model.predict(val, trained),
        model.predict(test, trained),
    )
