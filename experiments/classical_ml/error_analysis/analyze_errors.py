"""Stage 1. Reproduce the review of the frozen Train OOF predictions."""

import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src.data import read_predictions
from src.classical_ml.candidates import Chat, normalize_price
from experiments.common import write_json
from src.classical_ml.candidates import fingerprint, load_chats


def error_type(chat: Chat, price: str, ranked: list[str] | None) -> str:
    """Assign a primary observable error category without semantic guessing."""
    target = chat.target
    if target == price:
        return "correct"
    if target == "NONE":
        return "false_positive"
    if chat.messages and not any(
        not m["side"] and target in m["text"] for m in chat.messages
    ):
        return "gold_not_in_buyer_text"
    if ranked is not None and target not in ranked:
        return "gold_not_in_stored_candidates"
    if price == "NONE":
        return "false_negative"
    if chat.messages and not any(
        not m["side"] and price in m["text"] for m in chat.messages
    ):
        return "invalid_buyer_span"
    expected, actual = normalize_price(target), normalize_price(price)
    if expected is not None and actual == expected:
        return "same_value_wrong_span"
    if price in target or target in price:
        return "overlapping_span_text"
    return "wrong_price"


# Manual dialogue review, indexed by zero-based row in the pinned Train split.
# The same chat_id may carry different labels. Never use these annotations as features.
TRAIN_SHA = "222b04eb97cb5e986c770d2cec20ecd6b0e6cd590e90a3d4e6c44495c518bf41"
OOF_SHA = "c9e1dccca837848a2822fb8760f1d17c7d04b5c4e4d86a28fa1ddc1896eb442b"
REVIEW = {
    "Implicit budget": "18 1057 1306 2086 2110 2375 2684 3064 4296 5010 5242 6369 6479 6549 6626 6884 6904 8149 8450 8620 9051 9492 9640 9726 10945 12575 12858 13135 13589 14926 15226 15474 17972",
    "Competing offers": "130 654 887 2294 3128 3491 4668 4877 5481 5900 5991 6679 7622 8212 8289 8318 8702 8939 10058 10134 10547 11807 13192 13206 13327 13584 14609 15047 15095 16102 17901 18552 18805 18919",
    "Other or previous price": "170 510 792 953 961 1121 1382 1427 1564 1795 2027 2208 2992 3143 3257 3664 4012 4276 4976 5249 5411 5598 5751 5964 6011 6033 6555 6717 7055 7084 7983 8093 8139 8190 8667 8831 9471 9483 9964 10133 10143 10244 10351 10407 10974 11188 11203 11267 11591 11663 11790 12941 12955 13600 13919 14261 14524 14959 15582 15691 16020 16086 16799 16963 17072 17339 17624 17627 17665 17734 18283 18667 18807 18856 18964",
    "Equivalent notation": "189 450 2003 3186 3954 4068 4131 4861 7077 7916 9302 9976 10081 10786 11360 11369 11530 11909 12611 12814 13582 13595 14010 14283 14841 15500 15643 16031 16819 16969",
    "Order template": "194 3321 9163 12475 14013",
    "Selling or buyback": "219 795 1161 1601 2607 3076 3224 3404 3414 4136 4508 4754 4769 5150 5270 5277 6732 6783 6961 7370 7632 7669 8148 8263 8493 8599 8699 10029 10167 10525 10574 11055 11473 11906 12146 12268 12314 12496 12591 12816 13157 13805 13967 14830 14906 15346 15376 15470 15610 15842 15960 16704 16986 17273 17678 17679 17698 18463",
    "Unusual notation": "288 1274 1609 1689 2418 2736 2869 2931 3130 3607 5546 5604 5896 6878 7082 7374 7509 8931 8994 9966 10679 11772 13099 13577",
    "Price clarification": "358 471 567 712 721 723 1415 1772 1975 2203 2339 2452 2453 2472 2699 2848 2916 2965 3068 3073 3343 3788 4307 4374 4535 4583 4696 4823 4880 5585 5644 5801 5986 6174 6256 6562 6826 7454 7719 7748 7832 7837 7893 7981 8357 8391 8497 9224 9439 9563 9802 10195 10590 10715 10946 11239 11337 11553 11796 11945 12054 12078 12182 12407 12639 12680 12686 12960 13106 13213 13301 14028 14164 14207 14507 14707 15003 15279 15340 15702 15827 16267 16892 17246 17448 17635 17832 17966 18461 18892 18971 19011",
    "Extra or missing words": "382 880 1339 1624 1979 2270 2365 4814 5349 5868 5911 6416 6720 6882 7322 8217 8291 10365 10372 11287 12340 12995 13073 14114 14351 14966 15131 15308 15453 15636 15741 17238 17366 17782 17817 18977",
    "Short reply": "403 499 687 856 1045 1476 2605 3822 3852 3936 4016 4636 5069 5223 5380 5571 6193 7147 7262 7373 7960 7966 8001 8175 8248 8334 8362 8608 8859 9015 9068 9440 9786 9819 10748 10933 11316 11717 11960 12111 12521 13155 13687 15432 15995 16340 16429 17217 17552 17991 18067 18150 18197 18272 18423 18575 18676 19119",
    "Different items or units": "496 772 2087 5090 8174 9723 9731 15171 16735 17993 18946",
    "Missed deal": "592 752 811 859 1267 1304 2395 3935 4195 4566 4640 4939 5393 5446 5476 6889 7049 8160 8204 8897 9920 10018 11082 11302 11352 12387 12473 12731 13523 13696 13914 14130 14316 14672 15862 16037 16265 16286 16500 19045 19093",
    "Ambiguous context": "620 1107 1208 1527 1793 1849 2798 3124 3754 4609 4715 4848 5156 5168 5552 5940 7804 9586 10046 10473 10537 10639 11325 11357 11696 12255 13163 13484 13609 14389 14967 16179 16662 16695 17230 17480 17539 17779 17809 17999 18017",
    "Range or alternatives": "621 1086 1331 2468 3017 3019 3806 3944 5094 5275 6417 6718 7067 7899 7956 9178 10100 13241 14752 14876 15565 15830 17276 17650 17708 19049",
    "Offer labelled NONE": "992 1015 1326 1555 2126 2296 2324 2715 5816 5978 6967 7608 9124 9126 10340 12931 13007 13024 13507 13690 13949 14067 14183 14942 15035 16315 16457 16770 16883 17216 17848 18066 18191 18271 18759",
    "Fee or discount": "1130 1554 1688 2068 2862 3007 3380 4038 4053 4146 4677 5280 6280 7714 7877 7955 8490 9275 9728 10647 11197 11237 11241 11527 11662 12331 12827 13466 13470 13945 14025 14699 14781 16214 16659 17401 17735 17997 18125 18549 18561",
    "Non-price number": "1400 1883 4708 5039 6263 6401 7226 8027 8692 9138 9152 9170 9374 9477 10488 10870 12488 13574 13874 14603 14829 15913 16087 16346 16481 17900 19015",
    "Rejected or hypothetical": "2501 2696 2789 3225 4150 5189 5306 6244 7043 7643 7764 7905 8714 9008 9105 11430 12641 12914 14673 17062 17209 18459 19102",
    "Revised amount": "4072 5687",
    "Scale omitted": "4209 5201 6870 8975 9569 9891 10376 12100 12106 12651",
    "Mixed languages": "7096 7139 8049 15295 17368 17965",
}
CATEGORIES = ["False Positive", "False Negative", "Wrong Price", "Wrong Span"]
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
SPAN_REASONS = {"Extra or missing words", "Equivalent notation"}
UNCLEAR = {
    "Ambiguous context",
    "Offer labelled NONE",
    "Short reply",
    "Mixed languages",
    "Order template",
}
NOTES = {
    13638: "Время просмотра квартиры принято за сумму.",
    2653: "Явное предложение немедленно забрать товар не прошло обе проверки.",
    2464: "Уточнение цены перед просмотром недвижимости.",
    1234: "Другая сумма вытеснила прямое предложение покупки.",
}
UNCERTAIN_AMOUNT = set()


def infer_topic(chat, row):
    import re

    price = row["prediction"]
    target = row["target"]
    text = price if price != "NONE" else target
    utterances = [
        m["text"].lower() for m in chat.messages if not m["side"] and text in m["text"]
    ]
    msg = " ".join(utterances)
    if target != "NONE" and price != "NONE":
        if normalize_price(target) is not None and normalize_price(
            target
        ) == normalize_price(price):
            return "Equivalent notation"
        if re.sub(r"\D", "", target) == re.sub(r"\D", "", price) and (
            price in target or target in price
        ):
            if re.search("тыс|млн|[кт]$", target + " " + price, re.I):
                return "Scale omitted"
            return "Extra or missing words"
    checks = [
        (
            "Rejected or hypothetical",
            r"не готов|дорого|не могу|не потяну|много|не буду",
        ),
        (
            "Non-price number",
            r"\b(?:км|час|метр|см|мм|лет|год|кг|числа)|%|посмотр.*\d+[.:]\d\d",
        ),
        (
            "Selling or buyback",
            r"могу отдать|продам|выкупаете|купите|скуп|отдам|дадите за",
        ),
        (
            "Other or previous price",
            r"покупал|предлагали|другие|наш[её]л|обошл|уже договор|у других|купил",
        ),
        ("Range or alternatives", r"\d\s*[-–—]\s*\d|от .+ до "),
        ("Fee or discount", r"доплат|залог|скидк|сброс|аванс|комисс|взнос"),
        ("Implicit budget", r"предел|бюджет|не более|потолок|максимум"),
        ("Price clarification", r"стоимость|стоит|цена|уточн|правильно|все за"),
        (
            "Missed deal" if target != "NONE" else "Offer labelled NONE",
            r"предлаг|заберу|куплю|предлож|отдад|возьму|реально купить",
        ),
    ]
    for label, pat in checks:
        if re.search(pat, msg):
            return label
    if price != "NONE" and target != "NONE":
        return (
            "Competing offers"
            if len(
                [
                    m
                    for m in chat.messages
                    if not m["side"] and re.search(r"\d", m["text"])
                ]
            )
            > 1
            else "Ambiguous context"
        )
    return "Short reply" if 0 < len(msg.split()) <= 3 else "Ambiguous context"


def load_oof():
    train_path = ROOT / "data/created/train_clean.csv"
    path = ROOT / "data/classical_ml/train_oof.csv"
    if (
        sha256(train_path.read_bytes()).hexdigest() != TRAIN_SHA
        or sha256(path.read_bytes()).hexdigest() != OOF_SHA
    ):
        raise ValueError("The manual review belongs to a different Train or OOF file")
    chats = load_chats(train_path)
    rows = list(read_predictions(path))
    for i, (chat, row) in enumerate(zip(chats, rows, strict=True)):
        if (i, chat.chat_id, chat.vertical, chat.target) != (
            row["row_index"],
            row["chat_id"],
            row["vertical"],
            row["target"],
        ):
            raise ValueError(f"OOF alignment failed at row {i}")
    return chats, rows


def review_error(chat, row, topic, conflict):
    gold, price = chat.target, row["prediction"]
    observed = error_type(chat, price, None)
    if observed == "false_positive":
        category = "False Positive"
    elif price == "NONE":
        category = "False Negative"
    elif topic in SPAN_REASONS:
        category = "Wrong Span"
    else:
        category = "Wrong Price"

    in_buyer = None if gold == "NONE" else observed != "gold_not_in_buyer_text"
    quotes = row["quotes"]
    ranked = [q["text"] for q in quotes]
    ranks = {text: i + 1 for i, text in enumerate(ranked)}
    raw = sorted(row["candidates"], key=lambda c: -c["score"])
    raw_ranks = [i + 1 for i, c in enumerate(raw) if c["text"] == gold]
    gold_rank = ranks.get(gold)
    present = bool(raw_ranks) if gold != "NONE" else None
    if present != (gold_rank is not None) and gold != "NONE":
        raise ValueError("Candidate and quote coverage differ")

    reason = topic
    if conflict:
        reason = "Conflicting labels"
    elif in_buyer is False:
        reason = "Missing buyer quote"
    elif category == "Wrong Span" and price.rstrip(".") == gold.rstrip("."):
        reason = "Final period"

    if gold == "NONE":
        mechanism = "Лишняя цитата прошла порог"
    elif not present:
        mechanism = "Эталона нет среди кандидатов"
    elif row["proposed_price"] == gold:
        mechanism = "Лидер отклонён при подтверждении или сравнении с порогом"
    elif price == "NONE":
        mechanism = "Другая цитата лидирует ниже порога"
    else:
        mechanism = "Выбрана другая цитата"

    if conflict or in_buyer is False:
        potential = "Ограничение разметки"
    elif topic in UNCLEAR or row["row_index"] in UNCERTAIN_AMOUNT:
        potential = "Неясно"
    elif not present and gold != "NONE":
        potential = "Нужна новая цитата"
    elif category == "Wrong Span":
        potential = "Проверка точного текста"
    elif category == "False Negative" and topic in {
        "Price clarification",
        "Other or previous price",
        "Selling or buyback",
        "Non-price number",
        "Rejected or hypothetical",
        "Fee or discount",
    }:
        potential = "Неясно"
    else:
        potential = "Проверка контекста"
    return {
        **row,
        "messages": chat.messages,
        "category": category,
        "reason": reason,
        "review_topic": topic,
        "mechanism": mechanism,
        "llm_potential": potential,
        "review_note": NOTES.get(row["row_index"]),
        "conflicting_targets": conflict,
        "amount_uncertain": row["row_index"] in UNCERTAIN_AMOUNT,
        "gold_in_buyer_text": in_buyer,
        "gold_in_candidates": present,
        "gold_rank": gold_rank,
        "gold_raw_rank": min(raw_ranks, default=None),
        "gold_score": quotes[gold_rank - 1]["decision_score"] if gold_rank else None,
        "proposed_rank": ranks.get(row["proposed_price"]),
    }


def collect_errors(chats, rows):
    annotations = {}
    for reason, indices in REVIEW.items():
        for i in map(int, indices.split()):
            if i in annotations:
                raise ValueError(f"Two review labels at row {i}")
            annotations[i] = reason
    labels = defaultdict(set)
    for chat in chats:
        labels[fingerprint(chat)].add(chat.target)
    errors = []
    for i, (chat, row) in enumerate(zip(chats, rows, strict=True)):
        if chat.target != row["prediction"]:
            targets = labels[fingerprint(chat)]
            reviewed = i in annotations
            errors.append(
                review_error(
                    chat,
                    row,
                    annotations.pop(i, None) or infer_topic(chat, row),
                    sorted(targets) if len(targets) > 1 else [],
                )
            )
            errors[-1]["source"] = "prior review" if reviewed else "context cues"
    if annotations:
        raise ValueError("Annotations include correct predictions")
    return errors


def signals(row):
    """Descriptive slices using only observable prediction fields."""
    quotes = row["quotes"]
    score = row["decision_score"]
    if score is not None and abs(score - row["threshold"]) < 0.10:
        yield "Threshold distance < 0.10"
    if row["prediction"] == "NONE" and row["chat_probability"] > 0.70:
        yield "NONE with chat probability > 0.70"
    if row["prediction"] != "NONE" and row["chat_probability"] < 0.30:
        yield "Price with chat probability < 0.30"
    if len(quotes) > 1 and quotes[0]["decision_score"] > 0.15:
        if quotes[0]["decision_score"] - quotes[1]["decision_score"] < 0.10:
            yield "Margin < 0.10 with first score > 0.15"
    if any(
        abs(c["linear_score"] - c["lightgbm_score"]) > 0.40 for c in row["candidates"]
    ):
        yield "LR and LightGBM disagreement > 0.40"
    if len({c["message_id"] for c in row["candidates"] if c["score"] >= 0.25}) > 1:
        yield "Candidates scoring at least 0.25 in different messages"


def plot(rows, errors):
    navy, gray = "#142e48", "#466077"
    colors = ["#215f9c", "#b8560f", "#068078", "#7954a6"]
    counts = Counter(e["category"] for e in errors)
    reasons = Counter(e["reason"] for e in errors)
    totals = Counter(r["vertical"] for r in rows)
    fig = plt.figure(figsize=(14, 11), facecolor="white")
    fig.text(
        0.045,
        0.94,
        "Buyer price extraction errors",
        fontsize=23,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.045,
        0.896,
        f"Train · 4 OOF folds    /    {len(errors)} errors in {len(rows)} chats    /    "
        f"{len(errors) / len(rows):.2%} disagreement",
        fontsize=13,
        color=gray,
    )
    for j, key in enumerate(CATEGORIES):
        x = 0.045 + j * 0.235
        fig.text(x, 0.83, key, color=colors[j], weight="bold", fontsize=14)
        fig.text(x, 0.78, str(counts[key]), color=navy, fontsize=23, weight="bold")
        fig.text(
            x + 0.067,
            0.783,
            f"{counts[key] / len(errors):.1%}",
            color=gray,
            fontsize=12,
        )

    def bars(ax, keys, field, descriptions):
        ax.set_axis_off()
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_xlim(0, max(Counter(e[field] for e in errors).values()) * 1.045)
        for j, key in enumerate(keys):
            values = Counter(e["category"] for e in errors if e[field] == key)
            left = 0
            for color, category in zip(colors, CATEGORIES):
                n = values[category]
                ax.barh(j, n, left=left, height=0.60, color=color)
                if field == "vertical" and n:
                    ax.text(
                        left + n / 2,
                        j,
                        str(n),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=9,
                    )
                left += n
            ax.text(
                -0.025,
                j,
                key,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                color=navy,
                fontsize=11,
            )
            ax.text(
                1,
                j,
                descriptions[key],
                transform=ax.get_yaxis_transform(),
                color=navy,
                va="center",
                fontsize=11,
                weight="bold",
            )

    fig.text(0.045, 0.716, "Errors by vertical", fontsize=15, color=navy, weight="bold")
    fig.text(0.816, 0.716, "Count / share", color=gray, fontsize=10)
    verticals = Counter(e["vertical"] for e in errors)
    bars(
        fig.add_axes([0.321, 0.563, 0.495, 0.133]),
        VERTICALS,
        "vertical",
        {v: f"{verticals[v]}   /   {verticals[v] / totals[v]:.2%}" for v in VERTICALS},
    )
    fig.text(
        0.045, 0.507, "Likely cause or context", fontsize=15, color=navy, weight="bold"
    )
    ordered = [label for label, _ in reasons.most_common()]
    for i, labels in enumerate([ordered[:12], ordered[12:]]):
        bars(
            fig.add_axes([0.266 + i * 0.48, 0.091, 0.164, 0.389]),
            labels,
            "reason",
            reasons,
        )
    fig.text(
        0.045,
        0.04,
        "Colors represent error categories. Each error has one primary context.",
        fontsize=11,
        color=gray,
    )
    fig.savefig(HERE / "results.png", dpi=160)
    plt.close(fig)


def report(rows, errors):
    total = Counter(s for r in rows for s in signals(r))
    missed = Counter(s for r in errors for s in signals(r))
    slices = "\n".join(
        f"| {s} | {missed[s]} / {total[s]} | {missed[s] / total[s]:.1%} |"
        for s in sorted(total, key=lambda s: missed[s] / total[s], reverse=True)
    )
    by_rank = []
    for category in CATEGORIES + ["All with a price"]:
        group = [
            e
            for e in errors
            if (
                e["target"] != "NONE"
                if category == "All with a price"
                else e["category"] == category
            )
        ]
        ranks = Counter(e["gold_rank"] for e in group)
        positions = [
            ranks[1],
            ranks[2],
            ranks[3],
            sum(n for k, n in ranks.items() if k and k > 3),
            ranks[None],
        ]
        cells = (
            " | ".join(map(str, positions))
            if category != "False Positive"
            else "— | — | — | — | —"
        )
        by_rank.append(f"| {category} | {len(group)} | {cells} |")
    table = "\n".join(by_rank)
    topics = Counter(e["reason"] for e in errors)
    ordered = "\n".join(f"| {key} | {num} |" for key, num in topics.most_common())
    seen = sum(e["source"] == "prior review" for e in errors)
    document = f"""# Price extraction errors

There are {len(errors)} mismatches in {len(rows)} Train OOF chats ({len(errors) / len(rows):.2%}). Ranks refer to the quote list before the extra Goods confirmation.

| Type | Count | 1 | 2 | 3 | Lower | Absent |
|---|---:|---:|---:|---:|---:|---:|
{table}

We matched {seen} cases to previous human-readable reviews by conversation, prediction and label. The remaining {len(errors) - seen} cases use context cues with spot checks. The categories describe plausible explanations. Some examples remain ambiguous.

| Context | Count |
|---|---:|
{ordered}

In one Realty conversation the model treated a viewing time as an offer. Another buyer offered immediate collection but the Goods confirmation rejected the quote. Competing offers also misled the ranker. A reviewer can inspect neighboring turns and repair boundaries. Conflicting labels and missing source quotes limit recovery.

## Router signals

| Signal | Errors / chats | Rate |
|---|---:|---:|
{slices}

![Results](results.png)
"""
    (HERE / "report.md").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    chats, rows = load_oof()
    errors = collect_errors(chats, rows)
    write_json(HERE / "errors.json", errors)
    report(rows, errors)
    plot(rows, errors)
    print(f"{len(errors)} errors out of {len(rows)} Train OOF rows")
