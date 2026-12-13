"""Rank uncertain classical predictions without calling an LLM."""

import json
import re
from pathlib import Path
from dataclasses import dataclass
from math import floor, log, log1p

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..classical_ml.candidates import ANCHOR, HIDDEN, SUFFIX, normalize_price
from ..classical_ml.features import PATTERNS


@dataclass(frozen=True)
class RouteDecision:
    needs_review: bool
    reasons: tuple[str, ...]
    risk_score: float = 0.0


def error_features(row: dict, messages: tuple | list) -> dict:
    """Extract inference-only features from one Stage 0 record and its dialogue."""
    quotes, spans = row["quotes"], row["candidates"]
    proposal = row["proposed_price"]
    is_none = int(row["prediction"] == "NONE")
    chat = row["chat_probability"]
    top = quotes[0]["decision_score"] if quotes else 0.0
    second = quotes[1]["decision_score"] if len(quotes) > 1 else 0.0
    chosen = row["decision_score"] or 0.0
    amounts = {q["text"]: normalize_price(q["text"]) for q in quotes}
    values = set(amounts.values()) - {None}
    raw = sorted(spans, key=lambda c: -c["score"])
    best = next((c for c in raw if c["text"].strip() == proposal), None)
    linear = max(spans, key=lambda c: c["linear_score"], default=None)
    tree = max(spans, key=lambda c: c["lightgbm_score"], default=None)
    strong = [c for c in spans if c["score"] >= 0.25]
    i = best["message_id"] if best else 0
    text = messages[i]["text"] if best else ""
    before = text[: best["start"]] if best else ""
    after = text[best["end"] :] if best else ""
    local = before[-55:] + " " + after[:55]
    prev = messages[i - 1]["text"] if i else ""
    earlier_seller = " ".join(m["text"] for m in messages[:i] if m["side"])
    repeated = bool(
        proposal
        and re.search(
            r"(?<!\d)" + re.escape(proposal) + r"(?!\d)", earlier_seller, re.I
        )
    )
    later = [
        c["score"]
        for c in spans
        if c["message_id"] > i and c["text"].strip() != proposal
    ]
    amount = amounts.get(proposal)
    features = {
        "vertical": row["vertical"],
        "is_none": is_none,
        "candidate_count": len(spans),
        "quote_count": len(quotes),
        "unique_amounts": len(values),
        "top_score": top,
        "second_score": second,
        "margin": top - second,
        "raw_top": raw[0]["score"] if raw else 0.0,
        "raw_second": raw[1]["score"] if len(raw) > 1 else 0.0,
        "decision_score": chosen,
        "threshold": row["threshold"],
        "threshold_distance": abs(chosen - row["threshold"]),
        "decision_override": int(chosen < top),
        "rule_shift": max(
            (abs(q["decision_score"] - q["adjusted_score"]) for q in quotes),
            default=0.0,
        ),
        "chat_probability": chat,
        "chat_disagreement": chat if is_none else 1 - chat,
        "chat_uncertainty": min(chat, 1 - chat),
        "ranker_disagreement": int(
            bool(spans) and linear["text"].strip() != tree["text"].strip()
        ),
        "max_component_gap": max(
            (abs(c["linear_score"] - c["lightgbm_score"]) for c in spans), default=0.0
        ),
        "proposal_lr": best["linear_score"] if best else 0.0,
        "proposal_lgbm": best["lightgbm_score"] if best else 0.0,
        "strong_messages": len({c["message_id"] for c in strong}),
        "later_rival": max(later, default=0.0),
        "same_amount_variants": sum(v == amount for v in amounts.values())
        if amount is not None
        else 0,
        "span_period": int(
            bool(proposal and (proposal.endswith(".") or after.startswith(".")))
        ),
        "message_count": len(messages),
        "short_reply": int(bool(text) and len(text.strip()) <= 12),
        "repeats_seller": int(repeated),
        "question": int("?" in text),
        "external_price": int(
            bool(
                re.search(
                    r"предложили|мне предлаг|другой мастер|наш[её]л|у других|раньше|покупал",
                    local,
                    re.I,
                )
            )
        ),
        "reverse_sale": int(
            bool(
                re.search(
                    r"прода[юм]|выкуп|купите|скупаете|сдать|забер[её]те", local, re.I
                )
            )
        ),
        "correction": int(
            bool(re.search(r"ошиб|поправ|точнее|опечат|передум|много\b", local, re.I))
        ),
        "unit_context": int(
            bool(
                re.search(
                    r"\b(?:кг|км|шт|см|мм|м2|кв|гб|gb|лет|час\w*)\b",
                    local + " " + prev[-60:],
                    re.I,
                )
            )
        ),
        "payment_period": int(
            bool(re.search(r"сутки|месяц|за день|в неделю", text, re.I))
        ),
    }
    features.update(
        {
            f"context_{k}": int(bool(pattern.search(local)))
            for k, pattern in PATTERNS.items()
        }
    )
    # Context of the proposed quote, including the seller's latest question.
    seller = next((m["text"] for m in reversed(messages[:i]) if m["side"]), "")
    tail = " ".join(m["text"] for m in messages[i + 1 :] if not m["side"])
    prior = seller[-160:].lower()
    features.update(
        {
            "turn_budget_question": int(
                bool(
                    re.search(
                        r"бюджет|рассчитыва|предложите|ваша цена|сколько дадите|какую сумму",
                        prior,
                    )
                )
            ),
            "turn_quantity_question": int(
                bool(
                    re.search(
                        r"како[ейг]|размер|сколько (?:штук|нужно|дней)|вес|метр|количест|дат[ау]|возраст",
                        prior,
                    )
                )
            ),
            "turn_asking_price": int(
                bool(
                    re.search(
                        r"сколько стоит|по ч[её]м|какая цена|цена за|правильно понял|это за|верно|стоит ли",
                        text,
                        re.I,
                    )
                )
            ),
            "turn_quote_question": int("?" in after[:6]),
            "turn_direct_offer": int(
                bool(
                    re.search(
                        r"заберу|куплю|да[юм]|предлож[иу]|готов|приеду|возьму|согласны|отдадите",
                        local,
                        re.I,
                    )
                )
            ),
            "turn_reply_after_question": int(
                "?" in prior and len(text.strip()) <= 18 and bool(text)
            ),
            "turn_response_reject": int(
                bool(
                    re.search(
                        r"нет\b|мало|не отдам|без торга|не интерес|последн|крайн",
                        next((m["text"] for m in messages[i + 1 :] if m["side"]), ""),
                        re.I,
                    )
                )
            ),
            "turn_later_offer": int(
                bool(later) and bool(PATTERNS["offer"].search(tail))
            ),
            "turn_offer_elsewhere": int(
                any(
                    not m["side"] and j != i and PATTERNS["offer"].search(m["text"])
                    for j, m in enumerate(messages)
                )
            ),
            "turn_price_count": len({c["message_id"] for c in spans}),
            "turn_position": i / max(1, len(messages) - 1),
            "turn_short": len(text),
            "turn_previous_numbers": len(re.findall(r"\d+", prior)),
            "turn_multivalue": len(re.findall(r"\d+", text)),
            "turn_near_extra": int(
                bool(PATTERNS["extra"].search(before[-18:] + " " + after[:18]))
            ),
            "turn_left_reject": int(bool(PATTERNS["reject"].search(before[-40:]))),
        }
    )

    # Match independent amount mentions against the stored span boundaries.
    uncovered = money = offer = 0
    by_message = {}
    for c in spans:
        by_message.setdefault(c["message_id"], []).append((c["start"], c["end"]))
    for j, msg in enumerate(messages):
        if msg["side"]:
            continue
        body = HIDDEN.sub(lambda match: " " * len(match[0]), msg["text"])
        for match in ANCHOR.finditer(body):
            a, b = match.span()
            options = by_message.get(j, ())
            if not any(start <= a and end >= b for start, end in options):
                uncovered += 1
                offer += int(
                    bool(PATTERNS["offer"].search(body[max(0, a - 32) : b + 32]))
                )
            suffix = SUFFIX.match(body, b)
            if suffix and not any(
                start <= a and end >= suffix.end() for start, end in options
            ):
                money += 1
    features.update(
        {
            "span_uncovered": uncovered,
            "span_missing_money": money,
            "span_missing_offer": offer,
            "span_cut_period": int(
                bool(
                    re.match(
                        r"\s*(?:в |за |/)\s*(?:сут|день|мес|час|недел)", after, re.I
                    )
                )
            ),
            "span_cut_suffix": int(bool(SUFFIX.match(after))),
            "span_numeric": int(bool(proposal and proposal.isdigit())),
            "span_decimal": int(bool(re.search(r"\d[,.]\d", proposal or ""))),
            "span_word": int(bool(proposal and not re.search(r"\d", proposal))),
            "span_unknown": int(best is not None and amount is None),
            "span_length": len(proposal or ""),
            "span_log_amount": log1p(amount or 0),
            "span_nested": sum(
                c["message_id"] == i
                and c["start"] <= best["start"]
                and c["end"] >= best["end"]
                and c["text"].strip() != proposal
                for c in spans
            )
            if best
            else 0,
        }
    )

    # Separate competing amounts from alternate spellings of the same offer.
    rivals = [q for q in quotes if q["text"] != proposal]
    different = [
        q["decision_score"]
        for q in rivals
        if amount is None or amounts[q["text"]] != amount
    ]
    weights = [max(0.0, q["decision_score"]) for q in quotes]
    total = sum(weights)
    lr = features["proposal_lr"]
    gb = features["proposal_lgbm"]
    rival = max(different, default=0.0)
    features.update(
        {
            "risk_quote_share": top / total if total else 0.0,
            "risk_quote_entropy": -sum(
                w / total * log(w / total) for w in weights if w > 0
            ),
            "risk_other_amount": rival,
            "risk_amount_gap": chosen - rival,
            "risk_same_amount": max(
                (
                    q["decision_score"]
                    for q in rivals
                    if amount is not None and amounts[q["text"]] == amount
                ),
                default=0.0,
            ),
            "risk_runner_below": abs(second - row["threshold"]),
            "risk_component_diff": lr - gb,
            "risk_lr_margin": lr
            - max(
                (c["linear_score"] for c in spans if c["text"].strip() != proposal),
                default=0.0,
            ),
            "risk_gbm_margin": gb
            - max(
                (c["lightgbm_score"] for c in spans if c["text"].strip() != proposal),
                default=0.0,
            ),
            "risk_offer_gap": chat - chosen,
            "risk_predicted_error": top if is_none else 1 - min(chosen, 1.0),
            "risk_combined": (chat * top if is_none else 1 - chat * min(chosen, 1.0)),
            "risk_ambiguity": second / (top + 1e-10),
            "risk_near_even": abs(chosen - 0.5),
            "risk_low_conflict": min(chat, 1 - top)
            if is_none
            else min(1 - chat, chosen),
        }
    )
    return features


def heuristic_risk(f):
    """Rank proximity to either the rejection boundary or a competing quote."""
    if not f["quote_count"]:
        return 0.0
    distance = f["threshold_distance"]
    if f["quote_count"] >= 2 and not f["is_none"]:
        distance = min(distance, f["margin"])
    return 1 / (1 + distance)


ROUTERS = {
    "R01": "Heuristic",
    "R02": "Logistic Regression",
    "R03": "CatBoost",
    "R04": "CatBoost + контекст",
    "R05": "R04 + полнота цитат",
    "R06": "Price / NONE",
    "R07": "CatBoostRanker",
    "R08": "R03 + конкуренция сумм",
    "R09": "CatBoost · все признаки",
}
SEED = 1337


def feature_names(name, features):
    """Keep the original R01–R03 input schema and isolate feature additions."""
    return [
        k
        for k in features
        if (not k.startswith("turn_") or name in ("R04", "R05", "R06", "R07", "R09"))
        and (
            not k.startswith("span_")
            or k == "span_period"
            or name in ("R05", "R06", "R07", "R09")
        )
        and (not k.startswith("risk_") or name in ("R06", "R07", "R08", "R09"))
    ]


@dataclass
class ErrorRouter:
    """Score Stage 0 feature dictionaries in batches, preserving row order."""

    name: str
    estimator: object = None
    preprocess: object = None
    review_threshold: float | None = None
    mode: str = "threshold"
    budget: float = 0.10

    def fit(self, features, target):
        if self.name == "R01":
            return self
        from catboost import CatBoostClassifier, CatBoostRanker

        names = feature_names(self.name, features[0])
        vectorizer = DictVectorizer(sparse=False)
        self.preprocess = (
            make_pipeline(vectorizer, StandardScaler())
            if self.name == "R02"
            else make_pipeline(vectorizer)
        )
        x = self.preprocess.fit_transform([{k: f[k] for k in names} for f in features])
        y = np.asarray(target)
        params = dict(
            depth=4,
            iterations=300,
            learning_rate=0.05,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
            thread_count=4,
        )
        if self.name == "R02":
            self.estimator = LogisticRegression(
                C=1.0, max_iter=1000, random_state=SEED
            ).fit(x, y)
        elif self.name == "R06":
            mode = np.array([f["is_none"] for f in features])
            self.estimator = [
                CatBoostClassifier(**params).fit(x[mode == k], y[mode == k])
                for k in (0, 1)
            ]
        elif self.name == "R07":
            # Shuffle within the fit fold to compare errors with correct rows in mixed lists.
            order = np.random.default_rng(SEED).permutation(len(y))
            self.estimator = CatBoostRanker(loss_function="PairLogit", **params)
            self.estimator.fit(x[order], y[order], group_id=np.arange(len(y)) // 96)
        elif self.name in ROUTERS:
            self.estimator = CatBoostClassifier(**params).fit(x, y)
        else:
            raise ValueError(self.name)
        return self

    def scores(self, features):
        if not len(features):
            return np.empty(0)
        if self.name == "R01":
            return np.array([heuristic_risk(f) for f in features])
        x = self.preprocess.transform(features)
        if self.name == "R06":
            mode = np.array([f["is_none"] for f in features])
            result = np.empty(len(features))
            for k, model in enumerate(self.estimator):
                if np.any(mode == k):
                    result[mode == k] = model.predict_proba(x[mode == k])[:, 1]
            return result
        if self.name == "R07":
            from scipy.special import expit

            return expit(self.estimator.predict(x))
        return self.estimator.predict_proba(x)[:, 1]

    def select_threshold(self, target, oof_scores):
        """Maximize error F1 on Train OOF, preferring fewer reviews for ties."""
        from sklearn.metrics import precision_recall_curve

        p, r, cutoffs = precision_recall_curve(target, oof_scores)
        f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
        self.review_threshold = float(cutoffs[np.flatnonzero(f1 == f1.max())[-1]])
        return self.review_threshold

    def review_mask(self, scores, mode=None, budget=None):
        """Use a fixed score cutoff or the highest risks within a batch quota."""
        risk = np.asarray(scores, dtype=float)
        if risk.ndim != 1 or not np.isfinite(risk).all():
            raise ValueError("Expected finite risk scores in one dimension")
        mode = self.mode if mode is None else mode
        if mode == "budget":
            fraction = self.budget if budget is None else budget
            if not 0 <= fraction <= 1:
                raise ValueError("Budget must be a fraction in [0, 1]")
            keep = np.zeros(len(risk), dtype=bool)
            keep[np.argsort(-risk, kind="stable")[: floor(len(risk) * fraction)]] = True
            return keep
        if mode != "threshold" or budget is not None:
            raise ValueError(
                "Select threshold or budget, supply a fraction only in budget mode"
            )
        if self.review_threshold is None or not 0 <= self.review_threshold <= 1:
            raise ValueError("Set a valid review_threshold before routing")
        return risk >= self.review_threshold

    def plan(self, features, mode=None, budget=None):
        scores = self.scores(features)
        mask = self.review_mask(scores, mode, budget)
        reason = "error_" + (self.mode if mode is None else mode)
        return [
            RouteDecision(bool(flag), (reason,) if flag else (), float(score))
            for flag, score in zip(mask, scores, strict=True)
        ]

    def importance(self):
        if self.name == "R01":
            return {}
        model = self.estimator
        if self.name == "R06":
            weights = np.mean([m.feature_importances_ for m in model], axis=0)
        elif self.name == "R07":
            weights = model.get_feature_importance(type="PredictionValuesChange")
        else:
            weights = (
                abs(model.coef_[0])
                if self.name == "R02"
                else model.feature_importances_
            )
        return dict(zip(self.preprocess.get_feature_names_out(), weights, strict=True))

    def save(self, folder: Path, features, **metadata):
        folder.mkdir(parents=True, exist_ok=True)
        config = dict(
            router=self.name,
            model=ROUTERS[self.name],
            features=feature_names(self.name, features[0]),
            review_threshold=self.review_threshold,
            mode=self.mode,
            budget=self.budget,
            **metadata,
        )
        if self.estimator is not None:
            config["preprocessing"] = [type(step).__name__ for step in self.preprocess]
            config["parameters"] = (
                self.estimator[0] if self.name == "R06" else self.estimator
            ).get_params()
        joblib.dump(
            (self.estimator, self.preprocess), folder / "router.joblib", compress=3
        )
        (folder / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n"
        )

    @classmethod
    def load(cls, folder: Path):
        config = json.loads((folder / "config.json").read_text())
        return cls(
            config["router"],
            *joblib.load(folder / "router.joblib"),
            review_threshold=config.get("review_threshold"),
            mode=config.get("mode", "threshold"),
            budget=config.get("budget", 0.10),
        )
