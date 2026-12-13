"""Train the price extractor locally and write the Stepik submission."""

import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from src.classical_ml import model, training
from src.classical_ml.candidates import load_chats
from src.metrics import _row_metrics

ROOT = Path(__file__).resolve().parent


def submit(test, answers, path):
    if len(set(c.chat_id for c in test)) != len(test):
        raise ValueError("Duplicate Test ID")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "answer.csv"
        with staged.open("w", encoding="utf-8", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["chat_id", "target_price"])
            for c, price in zip(test, answers, strict=True):
                if not price or (
                    price != "NONE"
                    and not any(
                        not m["side"] and price in m["text"] for m in c.messages
                    )
                ):
                    raise ValueError("Expected an exact buyer quote or NONE")
                out.writerow([c.chat_id, price])
        staged.replace(path)
    print(f"Wrote {len(answers)} answers to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/original")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--classical-only", action="store_true")
    parser.add_argument(
        "--hybrid", choices=["estimate", "offline", "live"], default="live"
    )
    parser.add_argument(
        "--limit", type=float, default=25.0, help="RouterAI spending limit in RUB"
    )
    args = parser.parse_args()
    if (
        not math.isfinite(args.limit)
        or args.limit < 0
        or (args.hybrid == "live" and not args.limit)
    ):
        parser.error("Live calls require a positive --limit")
    folder = ROOT / "artifacts/classical_ml"
    settings = json.loads((folder / "config.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    files = {s: args.data_dir / f"{s}.csv" for s in ("train", "val", "test")}
    if args.output.suffix.lower() != ".csv" or any(
        f.resolve() == args.output.resolve() for f in files.values()
    ):
        parser.error("Choose a separate output CSV")
    for s in ("val", "test"):
        if sha256(files[s].read_bytes()).hexdigest() != manifest["inputs"][s]["sha256"]:
            parser.error(f"Use original Stepik {s}.csv in the original order")
    val = load_chats(files["val"])
    train = training.clean_train(files["train"], val, settings["training_data_sha256"])
    print(f"Training set: {len(train)}", flush=True)
    key = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    work = ROOT / ".cache" / key
    weights = work / "classical.joblib"
    if not weights.exists():
        fitted = model.fit(train, settings)
        model.save_model(fitted, weights)
    else:
        fitted = joblib.load(weights)
    validation = model.predict(val, fitted)
    values = [r["prediction"] for r in validation]
    result = _row_metrics(val, values)
    (work / "validation.json").write_text(json.dumps(result, indent=2))
    print(f"Classical ML Validation Macro-F1 {result['macro_f1']:.10%}", flush=True)
    if result["macro_f1"] < settings["minimum_validation_f1"]:
        raise RuntimeError(
            "Classical ML quality below the required minimum. No submission written."
        )
    test = load_chats(files["test"])
    rows = model.predict(test, fitted)
    if not args.classical_only:
        from src.hybrid.training import hybrid

        answers = hybrid(
            ROOT,
            work,
            train,
            rows,
            settings,
            manifest,
            args.hybrid,
            args.limit,
        )
        if answers is None:
            return
    else:
        answers = [r["prediction"] for r in rows]
    submit(test, answers, args.output)


if __name__ == "__main__":
    main()
