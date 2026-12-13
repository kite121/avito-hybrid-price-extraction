from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .classical_ml.candidates import Chat


VERTICALS = ("Goods", "Transport", "Realty", "Services")


def stepik_score(chats: list[dict], predictions: dict) -> dict:
    """Calculate exact-match F1 for each vertical and its macro average."""
    by_vertical = {vertical: {"P": 0, "T": 0, "C": 0} for vertical in VERTICALS}
    for chat in chats:
        price = predictions[chat["chat_id"]]["target_price"]
        target = chat["target"]
        counts = by_vertical[chat["vertical"]]
        counts["P"] += price != "NONE"
        counts["T"] += target != "NONE"
        counts["C"] += price != "NONE" and price == target

    for counts in by_vertical.values():
        denominator = counts["P"] + counts["T"]
        counts["f1"] = 2 * counts["C"] / denominator if denominator else 0.0
    macro_f1 = sum(counts["f1"] for counts in by_vertical.values()) / len(VERTICALS)
    return {"macro_f1": macro_f1, "by_vertical": by_vertical}


def _price_metrics(chats: list[dict], predictions: dict) -> dict:
    """Report Stepik scores and outcomes for price and NONE examples."""
    score = stepik_score(chats, predictions)
    counts = score["by_vertical"].values()
    chats_with_price = sum(vertical["T"] for vertical in counts)
    score.update(
        {
            "exact_price_matches": sum(vertical["C"] for vertical in counts),
            "chats_with_price": chats_with_price,
            "false_positives_on_none": sum(
                chat["target"] == "NONE"
                and predictions[chat["chat_id"]]["target_price"] != "NONE"
                for chat in chats
            ),
            "chats_with_none": len(chats) - chats_with_price,
        }
    )
    return score


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return an undefined ratio as None."""
    return numerator / denominator if denominator else None


def _row_metrics(chats: list["Chat"], prices: list[str]) -> dict:
    """Score ordered predictions with the existing Stepik metric."""
    records, predictions = [], {}
    for i, (chat, price) in enumerate(zip(chats, prices, strict=True)):
        if chat.target is None or chat.target == "":
            raise ValueError("Evaluation requires labeled chats")
        records.append({"chat_id": i, "vertical": chat.vertical, "target": chat.target})
        predictions[i] = {"target_price": price}
    score = _price_metrics(records, predictions)
    for counts in score["by_vertical"].values():
        counts["precision"] = _ratio(counts["C"], counts["P"])
        counts["recall"] = _ratio(counts["C"], counts["T"])
    p, t, c = (
        sum(v[key] for v in score["by_vertical"].values()) for key in ("P", "T", "C")
    )
    none_matches = sum(
        chat.target == price == "NONE" for chat, price in zip(chats, prices)
    )
    score.update(
        {
            "precision": _ratio(c, p),
            "recall": _ratio(c, t),
            "exact_match_accuracy": _ratio(c + none_matches, len(chats)),
            "none_precision": _ratio(none_matches, len(chats) - p),
            "none_recall": _ratio(none_matches, len(chats) - t),
        }
    )
    return score
