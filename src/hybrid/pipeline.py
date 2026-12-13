"""Combine classical ML with budgeted, optional LLM review."""

import csv
import json
from hashlib import sha256

import numpy as np

from ..classical_ml.candidates import load_chats
from ..data import read_predictions
from .acceptance import Acceptance, acceptance_features, is_correction
from .reviewer import (
    load_prompts,
    MAX_OUTPUT,
    MODEL,
    request_key,
    review_batch,
    review_cache,
    validate_review,
)
from .router import ErrorRouter, error_features


def final_inputs(root, cfg, split):
    """Reuse the frozen Classical ML predictions in their original order."""
    manifest = json.loads((root / cfg["classical"]).read_text())
    source = manifest["inputs"][{"test": "test", "validation": "val"}[split]]
    snapshot = manifest["outputs"][split]
    for entry in (source, snapshot):
        if sha256((root / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Different input {entry['path']}")
    rows = list(read_predictions(root / snapshot["path"]))
    chats = load_chats(root / source["path"])
    router = ErrorRouter.load(root / cfg["router"])
    if router.name != cfg["router_id"]:
        raise ValueError("Router mismatch")
    for i, (r, c) in enumerate(zip(rows, chats, strict=True)):
        if (
            r["row_index"] != i
            or r["chat_id"] != c.chat_id
            or r["vertical"] != c.vertical
        ):
            raise ValueError("Classical ML order mismatch")
        r["messages"] = c.messages
    if split == "validation":
        with (root / "data/hybrid/confidence_router/validation.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            saved = list(csv.DictReader(f))
        for r, q in zip(rows, saved, strict=True):
            if r["chat_id"] != q["chat_id"] or r["row_index"] != int(q["row_index"]):
                raise ValueError("Router order mismatch")
        risk = [float(q[cfg["router_id"] + "_score"]) for q in saved]
    else:
        risk = router.scores([error_features(r, r["messages"]) for r in rows])
    return route_rows(router, rows, risk, cfg)


def route_rows(router, rows, risk, cfg):
    """Apply the locked batch quota and optional minimum risk."""
    mask = router.review_mask(risk, "budget", cfg["budget"]) & (
        np.asarray(risk) >= cfg["router_threshold"]
    )
    for row, s, selected in zip(rows, risk, mask, strict=True):
        row.update(risk=float(s), selected=bool(selected))
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def run_final(
    root, split, *, estimate=False, live=False, env=None, limit=0.0, cache=()
):
    """Replay cached reviews by default. Only explicit live runs can call RouterAI."""
    folder = root / "artifacts/hybrid/final"
    cfg = json.loads((folder / "config.json").read_text())
    if (cfg["model"], cfg["max_output"], cfg["temperature"], cfg["reasoning"]) != (
        MODEL,
        MAX_OUTPUT,
        0,
        False,
    ):
        raise ValueError("Unsupported decoding settings")
    rows = final_inputs(root, cfg, split)
    prompt = load_prompts(root, cfg)
    path = root / f"data/hybrid/f02/{split}.csv"
    sources = [
        *cache,
        root / f"data/hybrid/prompt_optimization/{split}.csv",
        root / f"data/hybrid/llm_reviewer/{split}.csv",
    ]
    jobs = [(cfg["reviewer"], prompt, r, split) for r in rows if r["selected"]]
    if estimate or live:
        review_batch(jobs, path, sources, env, live=live and not estimate, limit=limit)
        if estimate:
            return
    cache = review_cache(sources)
    cache.update(review_cache([path]))
    if cfg["acceptance"]:
        model = Acceptance.load(root / cfg["acceptance"])
        model.threshold = cfg["acceptance_threshold"]
    else:
        model = Acceptance("A01")
    outputs = apply_reviews(rows, prompt, cache, model, cfg["reviewer"])
    write_rows(path, outputs)
    if split == "test":
        write_rows(
            folder / "answer.csv",
            [
                dict(chat_id=r["chat_id"], target_price=r["final_prediction"])
                for r in outputs
            ],
        )
    print(
        split,
        len(rows),
        "reviewed",
        len(jobs),
        "accepted",
        sum(r["accepted"] for r in outputs),
    )
    return outputs


def apply_reviews(rows, prompt, cache, model, reviewer):
    """Validate every response, score changes and enforce exact buyer quotes."""
    changes, features, outputs = [], [], []
    for r in rows:
        rec = {
            k: r[k]
            for k in (
                "row_index",
                "chat_id",
                "vertical",
                "prediction",
                "target",
                "risk",
                "selected",
            )
            if k in r
        }
        rec.update(final_prediction=r["prediction"], accepted=0, acceptance_score="")
        outputs.append(rec)
        if not r["selected"]:
            continue
        key, _ = request_key(prompt, r)
        if key not in cache:
            raise RuntimeError(
                f"Missing review at {r['row_index']}. Run --estimate before --live"
            )
        answer = cache[key]
        for field in (
            "raw_response",
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "cost_rub",
            "latency_s",
            "response_id",
            "start_time",
            "end_time",
            "cached",
        ):
            rec[field] = answer[field]
        p, err = validate_review(rec["raw_response"], r["messages"], r["prediction"])
        rec.update(
            request_hash=key,
            experiment=reviewer,
            validated_prediction=p,
            invalid_reason=err,
        )
        if is_correction(r["prediction"], p, err):
            changes.append(rec)
            features.append(acceptance_features(r, p, r["risk"], r["messages"]))
    scores = model.scores(features)
    for rec, s, ok in zip(changes, scores, model.decisions(scores), strict=True):
        rec.update(acceptance_score=float(s), accepted=int(ok))
        if ok:
            rec["final_prediction"] = rec["validated_prediction"]
    for r, rec in zip(rows, outputs, strict=True):
        price = rec["final_prediction"]
        if price != "NONE" and not any(
            not m["side"] and price in m["text"] for m in r["messages"]
        ):
            raise ValueError(f"Invalid buyer span at {r['row_index']}")
    return outputs
