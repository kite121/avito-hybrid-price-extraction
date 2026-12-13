"""Choose between the original answer and a valid, different Reviewer quote."""

import json
import re
from dataclasses import dataclass, field
from math import copysign, log1p
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..classical_ml.candidates import normalize_price
from ..classical_ml.features import PATTERNS


def is_correction(prediction, proposal, invalid_reason=""):
    """The Reviewer has already checked that non-NONE quotes are exact buyer spans."""
    return not invalid_reason and bool(proposal) and prediction != proposal


def quote_features(price, quotes, spans, messages):
    """Describe the strongest occurrence, including text outside candidate coverage."""
    present = price != "NONE"
    ranked = next(
        ((i, q) for i, q in enumerate(quotes, 1) if q["text"] == price), (0, {})
    )
    match = max(
        (s for s in spans if s["text"].strip() == price),
        key=lambda s: s["score"],
        default={},
    )
    pos = match.get("message_id", -1)
    if present and pos < 0:
        pos = next(
            (i for i, m in enumerate(messages) if not m["side"] and price in m["text"]),
            -1,
        )
    text = messages[pos]["text"] if pos >= 0 else ""
    start = match.get("start", text.find(price))
    left = text[:start] if start >= 0 else ""
    right = text[start + len(price) :] if start >= 0 else ""
    local = left[-45:] + " " + right[:45]
    prev = messages[pos - 1]["text"] if pos > 0 else ""
    seller = (
        " ".join(m["text"] for m in messages[:pos] if m["side"]) if pos >= 0 else ""
    )
    amount = normalize_price(price) if present else None
    return {
        "in_candidates": int(bool(ranked[0])),
        "rank": ranked[0],
        "score": ranked[1].get("decision_score", 0.0),
        "raw": match.get("score", 0.0),
        "linear": match.get("linear_score", 0.0),
        "gbm": match.get("lightgbm_score", 0.0),
        "log_amount": log1p(amount or 0),
        "unknown_amount": int(present and amount is None),
        "length": len(price) if present else 0,
        "position": (pos + 1) / max(1, len(messages)),
        "question": int("?" in text),
        "short": int(present and len(text.strip()) <= 12),
        "price_check": int(
            bool(
                re.search(
                    r"правильно|верно|цена за|это за|стоит|цена указ|по ч[её]м|стоимость",
                    local,
                    re.I,
                )
            )
        ),
        "direct_offer": int(
            bool(
                re.search(
                    r"заберу|куплю|предлож[иу]|готов|приеду|возьму|отдадите|могу дать",
                    local,
                    re.I,
                )
            )
        ),
        "budget_reply": int(bool(PATTERNS["budget"].search(prev))),
        "external": int(
            bool(
                re.search(
                    r"наш[её]л|предложили|раньше|покупал|прода[юм]|выкуп|другой мастер",
                    local,
                    re.I,
                )
            )
        ),
        "repeats_seller": int(
            present
            and bool(re.search(r"(?<!\d)" + re.escape(price) + r"(?!\d)", seller, re.I))
        ),
        "unit": int(
            bool(
                re.search(
                    r"\b(?:кг|км|шт|см|мм|м2|кв|гб|gb|лет|час\w*)\b",
                    local + " " + prev[-40:],
                    re.I,
                )
            )
        ),
        "trailing_dot": int(present and price.endswith(".")),
        "period": int(
            bool(
                re.search(r"сутки|месяц|за день|в неделю|/м|коммунал|ку\b", price, re.I)
            )
        ),
        "currency": int(bool(re.search(r"руб|₽|тыс|млн|[рктk]\.?$", price, re.I))),
        **{key: int(bool(pattern.search(local))) for key, pattern in PATTERNS.items()},
    }


def acceptance_features(classical, proposal, router_score, messages):
    """All inputs are available before ground truth is known."""
    ml = classical["prediction"]
    if not is_correction(ml, proposal):
        raise ValueError("Expected a changed, validated answer")
    quotes, spans = classical["quotes"], classical["candidates"]
    a = quote_features(ml, quotes, spans, messages)
    b = quote_features(proposal, quotes, spans, messages)
    old = normalize_price(ml) if ml != "NONE" else None
    new = normalize_price(proposal) if proposal != "NONE" else None
    comparable = old is not None and new is not None
    diff = new - old if comparable else 0.0
    top = quotes[0]["decision_score"] if quotes else 0.0
    runner = quotes[1]["decision_score"] if len(quotes) > 1 else 0.0
    decision = classical["decision_score"] or 0.0
    chat = classical["chat_probability"]
    return {
        "vertical": classical["vertical"],
        "router_score": float(router_score),
        "change": "NONE→Price"
        if ml == "NONE"
        else "Price→NONE"
        if proposal == "NONE"
        else "Price→Price",
        "chat_probability": chat,
        "chat_support": 1 - chat if proposal == "NONE" else chat,
        "top_score": top,
        "second_score": runner,
        "margin": top - runner,
        "decision_score": decision,
        "threshold_distance": abs(decision - classical["threshold"]),
        "candidate_count": len(spans),
        "quote_count": len(quotes),
        "max_component_gap": max(
            (abs(c["linear_score"] - c["lightgbm_score"]) for c in spans), default=0.0
        ),
        "llm_score_gap": b["score"] - a["score"],
        "llm_vs_top": b["score"] - top,
        "both_numeric": int(comparable),
        "same_value": int(comparable and old == new),
        "amount_diff_log": copysign(log1p(abs(diff)), diff),
        "amount_diff_relative": diff / max(1.0, old, new) if comparable else 0.0,
        "overlap": int(ml in proposal or proposal in ml),
        "dot_only": int(ml.rstrip(".") == proposal.rstrip(".")),
        "length_change": b["length"] - a["length"],
        "position_change": b["position"] - a["position"],
        "message_count": len(messages),
        **{"ml_" + k: v for k, v in a.items()},
        **{"llm_" + k: v for k, v in b.items()},
    }


def rule_score(f):
    """A02. Fixed evidence weights, with a threshold selected on training folds."""
    if f["change"] == "Price→NONE":
        return min(
            1.0,
            0.48
            + 0.26 * f["router_score"]
            + 0.18 * (1 - f["chat_probability"])
            + 0.14
            * max(f["ml_external"], f["ml_extra"], f["ml_unit"], f["ml_price_check"])
            - 0.18 * f["ml_direct_offer"],
        )
    evidence = max(f["llm_direct_offer"], f["llm_budget"], f["llm_budget_reply"])
    suspect = max(
        f["llm_external"],
        f["llm_extra"],
        f["llm_price_check"],
        f["llm_reject"],
        f["llm_unit"],
    )
    risk = (
        0.28
        + 0.24 * f["router_score"]
        + 0.16 * f["chat_probability"]
        + 0.10 * f["llm_in_candidates"]
        + 0.12 * evidence
        - 0.20 * suspect
        - 0.09 * f["llm_repeats_seller"]
        - 0.10 * f["dot_only"]
        - 0.07 * f["llm_question"] * (1 - evidence)
        + 0.12 * f["llm_score_gap"]
    )
    return min(1.0, max(0.0, risk))


@dataclass
class Acceptance:
    name: str
    threshold: float = 0.5
    params: dict = field(default_factory=dict)
    preprocess: object = None
    model: object = None

    def fit(self, features, target):
        if self.name in ("A00", "A01", "A02"):
            return self
        vector = DictVectorizer(sparse=False)
        if self.name == "A03":
            self.preprocess = make_pipeline(vector, StandardScaler())
            self.model = LogisticRegression(
                solver="liblinear", max_iter=1500, random_state=42, **self.params
            )
        elif self.name == "A04":
            self.preprocess = vector
            self.model = CatBoostClassifier(
                random_seed=42,
                thread_count=3,
                verbose=False,
                allow_writing_files=False,
                **self.params,
            )
        else:
            raise ValueError(self.name)
        self.model.fit(self.preprocess.fit_transform(features), target)
        return self

    def scores(self, features):
        if not len(features):
            return np.empty(0)
        if self.name in ("A00", "A01"):
            return np.full(len(features), float(self.name == "A01"))
        if self.name == "A02":
            return np.array([rule_score(f) for f in features])
        return self.model.predict_proba(self.preprocess.transform(features))[:, 1]

    def decisions(self, scores):
        return np.asarray(scores) >= self.threshold

    def choose(self, classical, proposal, router_score, messages, invalid_reason=""):
        original = classical["prediction"]
        if not is_correction(original, proposal, invalid_reason):
            return original
        f = acceptance_features(classical, proposal, router_score, messages)
        return proposal if self.decisions(self.scores([f]))[0] else original

    def importance(self):
        if self.model is None:
            return {}
        weights = (
            self.model.coef_[0]
            if self.name == "A03"
            else self.model.feature_importances_
        )
        return dict(zip(self.preprocess.get_feature_names_out(), weights, strict=True))

    def save(self, folder, **metadata):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        config = dict(
            name=self.name, threshold=self.threshold, params=self.params, **metadata
        )
        if self.model is not None:
            config["estimator"] = self.model.get_params()
            joblib.dump(
                (self.preprocess, self.model), folder / "acceptance.joblib", compress=3
            )
        (folder / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        cfg = json.loads((folder / "config.json").read_text())
        obj = cls(cfg["name"], cfg["threshold"], cfg["params"])
        if obj.name in ("A03", "A04"):
            obj.preprocess, obj.model = joblib.load(folder / "acceptance.joblib")
        return obj
