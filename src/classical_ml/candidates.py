"""Generate exact buyer spans and normalize amounts for ranking."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[dict, ...]
    target: str | None = None
    listing_price: float | None = None

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> "Chat":
        """Read a record in the competition CSV format."""
        payload = row["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        price = row.get("listing_price", row.get("price"))
        try:
            price = float(price) if price is not None else None
        except (ValueError, TypeError):
            price = None
        return cls(
            str(row["chat_id"]),
            row["vertical"],
            tuple(payload),
            row.get("target"),
            price,
        )


@dataclass(frozen=True)
class Candidate:
    message_id: int
    start: int
    end: int
    text: str
    value: float | None = None
    sources: tuple[str, ...] = ("regex",)

    @property
    def key(self) -> tuple[int, int, int]:
        return self.message_id, self.start, self.end


WORDS = {
    "ноль": 0,
    "один": 1,
    "одна": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "трех": 3,
    "двух": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "трехсот": 300,
    "пятьсят": 50,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "полтора": 1.5,
    "полторы": 1.5,
}
SLANG = {
    "полтинник": 50,
    "сотка": 100,
    "сотку": 100,
    "десятка": 10,
    "десятку": 10,
    "пятерка": 5,
    "пятерку": 5,
    "пятихатка": 500,
    "пятихатку": 500,
    "сотки": 100,
    "сотни": 100,
    "единичку": 1,
    "полмиллиона": 500000,
}
SCALES = r"миллион(?:а|ов|ы)?|милион(?:а|ов)?|мильон|тысяч(?:а|и|у|ей|ам|ами)?|тыщ(?:а|и|у)?|лям(?:а|ов|он)?|лимон(?:а|ов)?"
CURRENCY = r"руб(?:ль|ля|лей)?\.?|р\.?|₽|\$|€|доллар(?:а|ов)?|рэ"
UNIT = rf"(?:{SCALES}|млн\.?|мил\.?|мл|тыс\.?|тыр|кк|т\.?\s*р\.?|[кkмmт])"
NUMBER = r"\d+(?:[ \u00a0\u202f’']\d{3}(?!\d))*(?:[.,]\d+)*"
WORD_NUMBER = "|".join(sorted((*WORDS, *SLANG), key=len, reverse=True))
ATOM = rf"(?:{NUMBER}|(?<!\w)(?:{WORD_NUMBER}|{SCALES})(?!\w))"
ANCHOR = re.compile(ATOM, re.I)
SUFFIX = re.compile(
    rf"\s*(?:(?:{UNIT})(?![а-яa-zё])(?:\s*(?:{CURRENCY})(?![а-яa-zё]))?|(?:{CURRENCY})(?![а-яa-zё]))",
    re.I,
)
WORD_TAIL = re.compile(rf"\s+(?:{NUMBER}|(?:{WORD_NUMBER}|{SCALES})(?!\w))", re.I)
SCALE_SUFFIX = re.compile(rf"\s*(?:{SCALES}|млн\.?|мил\.?|[мm])(?![а-яa-zё])", re.I)
UNIT_ONLY = re.compile(rf"\s*(?:{UNIT})(?![а-яa-zё])", re.I)
PERIOD = re.compile(
    r"\s*(?:/\s*(?:мес(?:яц)?|час|кг)|в\s+месяц|\+\s*(?:ку|коммуналка))(?!\w)", re.I
)
HIDDEN = re.compile(r"https?://\S+|<[^<>]+>|\\u[0-9a-f]{4}", re.I)


def _scale(token: str) -> float | None:
    if re.fullmatch(
        r"миллион\w*|милион\w*|мильон|млн\.?|мил\.?|мл|лям\w*|лимон\w*|кк|[мm]", token
    ):
        return 1e6
    if re.fullmatch(r"тысяч\w*|тыщ\w*|тыс\.?|тыр|[кkт]|тр\.?", token):
        return 1e3
    return None


def normalize_price(text: str) -> float | None:
    """Return a numeric interpretation, not a submission answer."""
    text = text.lower().replace("ё", "е")
    text = re.split(r"/|\+|\bв\s+месяц", text, maxsplit=1)[0]
    text = re.sub(r"(?<=\d)\s*т\.?\s*р\.?$", " тыс", text)
    parts = re.findall(rf"{NUMBER}|[а-яa-z]+", text)
    total = current = 0.0
    seen = pending = False
    for part in parts:
        scale = _scale(part)
        if scale:
            total += (current if pending else 1) * scale
            current = 0.0
            seen, pending = True, False
        elif part in WORDS or part in SLANG:
            current += WORDS.get(part, SLANG.get(part, 0))
            seen = pending = True
        elif part[0].isdigit():
            number = re.sub(r"[\s’']+", "", part)
            if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", number):
                number = re.sub(r"[.,]", "", number)
            try:
                current += float(number.replace(",", "."))
                seen = pending = True
            except ValueError:
                return None
        elif re.fullmatch(r"руб\w*|р|рэ|доллар\w*", part):
            continue
        else:
            return None
    result = total + current
    return result if seen and result <= 1e15 else None


def _make(chat: Chat, index: int, start: int, end: int, source: str) -> Candidate:
    text = chat.messages[index]["text"]
    span = text[start:end]
    start += len(span) - len(span.lstrip())
    end -= len(span) - len(span.rstrip())
    span = text[start:end]
    return Candidate(index, start, end, span, normalize_price(span), (source,))


def regex_candidates(chat: Chat) -> list[Candidate]:
    """Enumerate plausible exact spans without discarding ambiguous numbers."""
    result = []
    for index, message in enumerate(chat.messages):
        if message["side"]:
            continue
        text = message["text"]
        visible = HIDDEN.sub(lambda match: " " * len(match[0]), text)
        for match in ANCHOR.finditer(visible):
            start, end = match.span()
            ends = {end}
            if match[0][0].isdigit():
                ends.add(start + len(re.match(r"\d+", match[0])[0]))
            scale_suffix = SCALE_SUFFIX.match(visible, end)
            if scale_suffix and re.search(
                r"[мm]\s*(?:²|2)", visible[end : scale_suffix.end() + 1], re.I
            ):
                scale_suffix = None
            if not match[0][0].isdigit() or scale_suffix:
                cursor = scale_suffix.end() if scale_suffix else end
                ends.add(cursor)
                for _ in range(6):
                    tail = WORD_TAIL.match(visible, cursor)
                    if not tail:
                        break
                    cursor = tail.end()
                    ends.add(cursor)
            for stop in tuple(ends):
                suffix = SUFFIX.match(visible, stop)
                if suffix and not re.search(
                    r"[мm]\s*(?:²|2)", visible[stop : suffix.end() + 1], re.I
                ):
                    ends.add(suffix.end())
                    if visible[suffix.end() - 1] == ".":
                        ends.add(suffix.end() - 1)
                    unit_only = UNIT_ONLY.match(visible, stop)
                    if unit_only:
                        ends.add(unit_only.end())
            for stop in tuple(ends):
                tail = PERIOD.match(visible, stop)
                if tail:
                    ends.add(tail.end())
            for stop in sorted(ends):
                result.append(_make(chat, index, start, stop, "regex"))
    return merge_candidates(chat, result)


def merge_candidates(chat: Chat, *groups: Iterable[Candidate]) -> list[Candidate]:
    """Merge only identical locations and preserve the original text."""
    merged = {}
    for group in groups:
        for candidate in group:
            i, a, b = candidate.key
            if not 0 <= i < len(chat.messages):
                raise ValueError("Candidate message index is invalid")
            message = chat.messages[i]
            if (
                message["side"]
                or not 0 <= a < b <= len(message["text"])
                or message["text"][a:b] != candidate.text
                or candidate.text != candidate.text.strip()
            ):
                raise ValueError("Candidate is not an exact buyer span")
            previous = merged.get(candidate.key)
            if previous:
                candidate = replace(
                    previous,
                    sources=tuple(sorted(set(previous.sources + candidate.sources))),
                    value=previous.value
                    if previous.value is not None
                    else candidate.value,
                )
            merged[candidate.key] = candidate
    return sorted(merged.values(), key=lambda c: c.key)


EXTRA_UNIT = re.compile(
    r"(?:\s*(?:[₽$€]|дирхам(?:ов|а)?|тисич|сот(?:ен)?|нал|потолок|тысяч\w*))",
    re.I,
)
EXTRA_RATE = re.compile(
    r"(?:\s*(?:\.\s*кг|/\s*сут(?:ки)?|в\s+сутки|за\s+(?:квадрат|1\s+кв\.?\s*м)|\+\s*(?:сч[её]тчики|[-−])))",
    re.I,
)
MONEY_RANGE = re.compile(rf"(?<!\w)({NUMBER})\s*[-–—/]\s*({NUMBER})")
NOISE_CONTEXT = re.compile(r"(?:телефон|артикул|пробег|номер|дата)\s*[:=]?\s*$", re.I)
TEL_LIKE = re.compile(r"^(?:\+?[78])?[\d\s()\-]{10,18}$")


def expanded_candidates(chat: Chat) -> list[Candidate]:
    """Extend V2 spans with observed rates, Unicode currency and range boundaries."""
    baseline = regex_candidates(chat)
    results = []
    for c in baseline:
        raw = chat.messages[c.message_id]["text"]
        tail = raw[c.end :]
        for pattern in (EXTRA_UNIT, EXTRA_RATE):
            match = pattern.match(tail)
            if match and (
                match.end() == len(tail)
                or not tail[match.end()].isalpha()
                or match[0].strip() in "₽$€"
            ):
                results.append(
                    _make(chat, c.message_id, c.start, c.end + match.end(), "extended")
                )
        if re.search(r"рубл(?:ей|ях|я|ь)$", c.text, re.I):
            boundary = c.start + c.text.casefold().rfind("рубл") + 3
            results.append(_make(chat, c.message_id, c.start, boundary, "boundary"))
        if (
            c.text[-1].isdigit()
            and re.fullmatch(r"\d+[.,]\d{3}", c.text)
            and tail.startswith(".")
        ):
            results.append(_make(chat, c.message_id, c.start, c.end + 1, "boundary"))
    for i, message in enumerate(chat.messages):
        if message["side"]:
            continue
        visible = HIDDEN.sub(lambda match: " " * len(match[0]), message["text"])
        for match in MONEY_RANGE.finditer(visible):
            start, end = match.span()
            if suffix := SUFFIX.match(visible, end):
                results.append(_make(chat, i, start, suffix.end(), "range"))
            if len(match[2]) >= 3:
                results.append(_make(chat, i, start, end, "punctuated"))
    return merge_candidates(chat, baseline, results)


def load_chats(path: str | Path) -> list[Chat]:
    """Load competition records from a CSV file."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [Chat.from_record(row) for row in csv.DictReader(stream)]


def fingerprint(chat: Chat) -> str:
    """Identify identical conversations independently of chat ID."""
    content = [(m["side"], m["text"]) for m in chat.messages]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def split_groups(chats: list[Chat]) -> np.ndarray:
    """Keep matching IDs and duplicate conversations in the same fold."""
    parents = list(range(len(chats)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    ids, digests = {}, {}
    for i, chat in enumerate(chats):
        for mapping, key in ((ids, chat.chat_id), (digests, fingerprint(chat))):
            if key in mapping:
                parents[root(i)] = root(mapping[key])
            else:
                mapping[key] = i
    return np.array([root(i) for i in range(len(chats))])


# Extend complete, visible tokens without changing offsets in the original message.
MONEY_END = re.compile(
    r"\s*(?:[.,]\s*)?(?:[тТ]\.?|тысч|тыс\.?|млн\.?|м\.|штук|тыщ|тысяч[аиу]?)"
    r"(?:\s*(?:р(?:уб)?\.?|₽))?(?![а-яa-z])",
    re.I,
)
PRICE_RATE = re.compile(
    r"\s*(?:(?:в|за|/)\s*(?:сутки|час|день|месяц|мес\.?|неделю)|\+\s*к[/.]?у)(?!\w)",
    re.I,
)


def price_candidates(chat):
    pool = expanded_candidates(chat)
    longer = []
    for c in pool:
        msg = chat.messages[c.message_id]["text"]
        for pattern in (MONEY_END, PRICE_RATE):
            match = pattern.match(msg, c.end)
            if match and (pattern is PRICE_RATE or c.text[-1].isdigit()):
                longer.append(
                    _make(chat, c.message_id, c.start, match.end(), "payment")
                )
    return merge_candidates(chat, pool, longer)
