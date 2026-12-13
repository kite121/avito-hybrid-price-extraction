"""Shared data preparation and frozen grouped price-model training."""

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from sklearn.model_selection import StratifiedGroupKFold

from .candidates import Chat, fingerprint, split_groups

SEED = 1337
QUOTAS = {
    "pilot50": {
        "Goods": (7, 6),
        "Transport": (6, 6),
        "Realty": (6, 7),
        "Services": (6, 6),
    },
    "dev300": {
        "Goods": (38, 37),
        "Transport": (38, 37),
        "Realty": (37, 38),
        "Services": (37, 38),
    },
    "error_mining300": {
        "Goods": (38, 37),
        "Transport": (38, 37),
        "Realty": (37, 38),
        "Services": (37, 38),
    },
}


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read CSV rows while preserving chat IDs as strings."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sample_chats(
    rows: list[dict[str, str]],
    quotas: dict[str, tuple[int, int]],
    excluded_ids: set[str],
) -> list[dict[str, str]]:
    """Sample unique chats using the price and NONE quotas per vertical."""
    id_counts = Counter(row["chat_id"] for row in rows)
    groups = defaultdict(list)
    for row in rows:
        chat_id = row["chat_id"]
        if id_counts[chat_id] == 1 and chat_id not in excluded_ids:
            groups[row["vertical"], row["target"] == "NONE"].append(row)

    rng = Random(42)
    sample = []
    for vertical, (price_count, none_count) in quotas.items():
        sample.extend(rng.sample(groups[vertical, False], price_count))
        sample.extend(rng.sample(groups[vertical, True], none_count))
    rng.shuffle(sample)
    return sample


WORD = re.compile(r"\w+", re.UNICODE)


def text_tokens(chat: Chat) -> tuple[str, ...]:
    """Normalize spaces, case and punctuation while retaining roles and numbers."""
    return tuple(
        word
        for message in chat.messages
        for word in (
            "@seller" if message["side"] else "@buyer",
            *WORD.findall(message["text"].casefold().replace("ё", "е")),
        )
    )


def shingles(tokens: tuple[str, ...]) -> set[tuple[str, ...]]:
    """Produce adjacent word signatures for near-duplicate screening."""
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))


def near_matches(
    sources: list[Chat], held: list[Chat], threshold: float = 0.90
) -> list[dict]:
    """Find normalized matches and high-overlap candidates via rare shared signatures."""
    lookup = defaultdict(list)
    hold_tokens, hold_sets = [], []
    exact = defaultdict(list)
    for index, chat in enumerate(held):
        tokens = text_tokens(chat)
        hold_tokens.append(tokens)
        exact[tokens].append(index)
        current = shingles(tokens) if len(tokens) >= 12 else set()
        hold_sets.append(current)
        for signature in current:
            lookup[signature].append(index)
    rows = []
    for index, chat in enumerate(sources):
        tokens = text_tokens(chat)
        scores = {i: 1.0 for i in exact.get(tokens, ()) if len(tokens) >= 4}
        if len(tokens) >= 12:
            current = shingles(tokens)
            counts = Counter(
                j
                for key in current
                if 0 < len(lookup.get(key, ())) <= 18
                for j in lookup[key]
            )
            for j, shared in counts.most_common(16):
                if j in scores or shared < 2:
                    continue
                other = hold_sets[j]
                union = len(current | other)
                similarity = len(current & other) / union if union else 0
                ratio = min(len(tokens), len(hold_tokens[j])) / max(
                    len(tokens), len(hold_tokens[j])
                )
                if similarity >= threshold and ratio >= threshold:
                    scores[j] = similarity
        for match, similarity in scores.items():
            if fingerprint(chat) != fingerprint(held[match]):
                rows.append(
                    {
                        "source_index": index,
                        "source_id": chat.chat_id,
                        "held_index": match,
                        "held_id": held[match].chat_id,
                        "similarity": similarity,
                    }
                )
    return rows


def without_matches(chats: list[Chat], held: list[Chat]) -> list[int]:
    """Exclude full groups that touch exact or high-overlap evaluation messages."""
    groups = split_groups(chats + held)
    blocked = set(groups[len(chats) :])
    near = near_matches(chats, held)
    blocked.update(groups[row["source_index"]] for row in near)
    return [i for i in range(len(chats)) if groups[i] not in blocked]


def grouped_splits(chats: list, folds: int, seed: int = 42):
    strata = [f"{chat.vertical}:{chat.target != 'NONE'}" for chat in chats]
    return StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(
        chats, strata, split_groups(chats)
    )


def clean_train(path, validation, expected):
    """Reconstruct the original exclusions in their original order."""
    rows = read_rows(path)
    held = list(validation)
    excluded = set()
    for quotas in QUOTAS.values():
        sample = sample_chats(rows, quotas, excluded)
        excluded.update(r["chat_id"] for r in sample)
        held.extend(Chat.from_record(r) for r in sample)
    chats = [Chat.from_record(r) for r in rows]
    keep = without_matches(chats, held)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows[i] for i in keep)
    if hashlib.sha256(text.getvalue().encode()).hexdigest() != expected:
        raise ValueError(
            "Training split mismatch. Use the original Stepik CSV files in their original order."
        )
    return [chats[i] for i in keep]


def oof_predictions(train, settings, manifest, work):
    """Refit both stages on group-disjoint partitions and restore training order."""
    import joblib

    from .model import fit, predict, save_model

    groups = split_groups(train)
    rows = [None] * len(train)
    for k, (tr, va) in enumerate(grouped_splits(train, 4, SEED)):
        file = work / f"fold_{k}.joblib"
        if file.exists():
            part = joblib.load(file)
        else:
            held = [train[i] for i in va]
            pool = [train[i] for i in tr]
            fitting = [pool[i] for i in without_matches(pool, held)]
            expected = manifest["folds"][k]
            if (
                len(fitting) != expected["fit"]
                or len(held) != expected["held"]
                or set(groups[tr]) & set(groups[va])
            ):
                raise ValueError("Different grouped training split")
            part = predict(held, fit(fitting, settings))
            save_model(part, file)
        for i, r in zip(va, part, strict=True):
            if r["chat_id"] != train[i].chat_id or rows[i] is not None:
                raise ValueError("Fold alignment error")
            rows[i] = dict(
                r,
                row_index=int(i),
                fold=k,
                group_id=int(groups[i]),
                target=train[i].target,
            )
        print(f"Classical OOF {k + 1}/4", flush=True)
    return rows
