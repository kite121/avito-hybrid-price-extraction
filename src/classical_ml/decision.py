"""Aggregate competing spans and apply the vertical decision threshold."""

import re
from math import exp

from .candidates import normalize_price


def adjust_trade(scores, params):
    """Compare credible offers that differ by at most one implied thousands unit."""
    amounts = {text: normalize_price(text) for text, p in scores.items() if p >= 0.12}
    for text, score in scores.items():
        current = amounts.get(text)
        balance = 0
        if current:
            for alternative, value in amounts.items():
                if not value or text in alternative or alternative in text:
                    continue
                ratio = current / value
                if ratio > 200:
                    ratio /= 1000
                if ratio < 0.005:
                    ratio *= 1000
                balance += int(1 < ratio <= 1.65) - int(0.6 <= ratio < 1)
        change = params["amount_bonus"] * ((balance > 0) - (balance < 0))
        if re.search(r"т\.\s*р\.$", text, re.I):
            change += params["abbr_bonus"]
        factor = exp(change)
        scores[text] = score * factor / (1 + score * (factor - 1))


def predictions(chats, pools, support, linear, tree, turns, policy):
    results = []
    idx = 0
    for i, (chat, spans, prob) in enumerate(zip(chats, pools, support, strict=True)):
        params = policy[chat.vertical]
        weight = params["boost_weight"]
        prior = min(max(float(prob), 1e-8), 1 - 1e-8)
        prior_odds = (prior / (1 - prior)) ** params["chat_weight"]
        candidates = []
        unique = {}
        for span in spans:
            lr, gb = float(linear[idx]), float(tree[idx])
            idx += 1
            mixed = gb * weight + lr * (1 - weight)
            factor = prior_odds * exp(params["turn_weight"] * turns[i][span.message_id])
            adjusted = mixed * factor / (1 + mixed * (factor - 1))
            candidates.append(
                dict(
                    text=span.text,
                    message_id=span.message_id,
                    start=span.start,
                    end=span.end,
                    linear_score=lr,
                    lightgbm_score=gb,
                    score=mixed,
                )
            )
            unique[span.text] = max(adjusted, unique.get(span.text, 0.0))
        if "amount_bonus" in params:
            adjust_trade(unique, params)
        quotes = [
            dict(text=text, adjusted_score=score, decision_score=score)
            for text, score in unique.items()
        ]
        quotes.sort(key=lambda q: q["decision_score"], reverse=True)
        cutoff = params["threshold"]
        amount = quotes[0]["text"] if quotes else None
        score = quotes[0]["decision_score"] if quotes else None
        results.append(
            dict(
                row_index=i,
                chat_id=chat.chat_id,
                vertical=chat.vertical,
                chat_probability=float(prob),
                threshold=cutoff,
                candidates=candidates,
                quotes=quotes,
                proposed_price=amount,
                decision_score=score,
                messages=chat.messages,
                prediction=amount if quotes and score >= cutoff else "NONE",
            )
        )
    return results
