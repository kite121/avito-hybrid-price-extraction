"""Lexical and numerical features for exact-span ranking."""

import math
import re
from collections import Counter

from .candidates import HIDDEN

TOKEN = re.compile(r"[а-яa-zё]+|\d+|[^\w\s]", re.I)
CUES = {
    "offer": r"\b(?:за|дам|даю|заберу|куплю|возьму|беру|предлож\w*|предлага\w*|отда\w*|уступ\w*)\b",
    "budget": r"бюджет|максимум|потолок|предел|рассчитыва|могу|готов",
    "reject": r"дорого|не готов|не потяну|не осилю|не могу|не устроит",
    "extra": r"доставк|доплат|скидк|залог|аванс|процент|взнос|сброс|скин",
    "nonprice": r"\b(?:год\w*|лет|час\w*|км|см|гб|gb|штук|метр\w*|дней|номер)\b|%",
    "negotiation": r"торг|договор|цена|стоимост|дешев|уступ|скид",
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in CUES.items()}


def tokens(text: str) -> list[str]:
    """Normalize digits while retaining lexical context."""
    return [
        "#" if t.isdigit() else t
        for t in TOKEN.findall(HIDDEN.sub(" ", text).lower().replace("ё", "е"))
    ]


# Describe what the number refers to on the two sides of the span.
TOPICS = {
    "take": r"заб[еи]р|забра|возьм|брать|куплю|купим|покупк|приеду|выкуплю|бер[уе]м?\b",
    "offer": r"предлаг|предлож[иу]|готов|дам\b|даю\b|заплачу|могу дать|согласен",
    "limit": r"бюджет|предел|макс|потолок|рас+чит|есть только|не более|потяну|уклад",
    "bargain": r"отда|отпуст|торг|продад|продаш|продаё|уступ|договор|сойд[её]м|возможно|сможем",
    "listed": r"цен[аеыу]|стои[тм]|указан|поч[её]м|в объявлен|актуаль|сколько|прайс|расцен",
    "previous": r"купил|покупал|предлагали|другие|дешевле|уже наш|наш[её]л|продал|обошл[ао]|мне да[юв]",
    "work": r"сдела|работ[уы]|выезд|ремонт|заказ|установ|аренд|переезд|перев[ео]з",
    "side": r"прода[юм]|выкупаете|у меня есть|оцените|купите|скуп|возьм[её]те|примете",
    "part": r"доплат|аванс|скид|скин|залог|доставк|первонач|комисс|взнос|сброс|рассроч|обмен",
    "refusal": r"дорог|много|не смогу|не потян|не готов|не устро|не интерес|не отдам|маловато|мало\b",
    "unit": r"\b(?:км|шт|штук\w*|час\w*|чел\w*|метр\w*|см|мм|дн\w*|год\w*|лет|кг|тонн\w*|гб|gb|размер\w*)\b|%",
    "deal": r"сегодня|налич|сразу|завтра|приед|сейчас|заб[еи]ра|на руки|срочн|нал\b",
}
BASIC_KEYS = tuple(TOPICS)
TOPICS.update(
    {
        "agreed": r"договорил|согласил|уже (?:взял|заказал|купил|сделал)|куплен|обошл|уже наш|наш[её]л|нашли|в прошл",
        "sell_offer": r"могу отдать|отдам|продам|выкупите|скупа|выкупаете|у меня есть|готов продать|принимаете|дадите за|забер[её]те",
        "check": r"правильно|получается|итого|в объявлении|написано|написан[аы]|указан|в описании|входит|за что|только за|всего будет|цена такая",
        "bid": r"за сколько|сколько дадите|дадите за|готовы купить|приобретаете|за сколько возьм|оценка|оценить",
        "competitor": r"мне (?:сказал|предложил|делал|предлага)|в другом|у других|в магазин|мастер|на сайте|уже есть|есть вариант",
        "quantity": r"площадь|площад[ьи]|размер|вес|рост|возраст|длина|ширина|высота|диаметр|этаж|квадрат|количество|объем|груз|кубов|на сколько дней",
        "reject_reply": r"никак|откаж|не получится|не пойдет|не отдам|не готов|не интересно|мало|низк|миним|дешев|нет|не торг|фиксирован|не прода|за такие|смешно",
        "positive_reply": r"можно|давайте|готов|приезжа|хорошо|договорились|соглас|устроит|окей|забирай|подходит",
        "direct": r"плачу|заплачу|возьму|забрал бы|мой вариант|мой предел|потолок|предлагаю|моя цена|приобрету|хочу купить|готов купить|мой бюджет|предложу|ищу за|рассмотрю|рассчитыва",
        "move": r"не больше|не более|в пределах|больше нет|только есть|если за|хотя бы|устроит|вместо|сумма|рассматрива|хотелось бы|уложиться",
        "schedule": r"сегодня|завтра|числа|январ|феврал|март|апрел|июн|июл|август|сентябр|октябр|ноябр|декабр|недел|минут|после|время",
    }
)
TOPICS = {k: re.compile(v, re.I) for k, v in TOPICS.items()}
BASIC = {k: TOPICS[k] for k in BASIC_KEYS}
LEFT_END = [
    r"\bза\s*$",
    r"\bдо\s*$",
    r"\bот\s*$",
    r"\bпо\s*$",
    r"\bна\s*$",
    r"(?:готов|куплю|заберу|предлагаю|могу дать|дам|даю|могу предложить)\s*(?:за|только)?\s*$",
    r"(?:максимум|потолок|бюджет|рассчитыва\w*)\s*(?:до|на|около)?\s*[:=-]?\s*$",
    r"(?:цен[ау]|скидк\w*|стоимость|залог|просят|стоит)\s*[:=-]?\s*$",
    r"\d\s*[-–—/]\s*$",
]
RIGHT_START = [
    r"^\s*\?",
    r"^\s*[-–—/]\s*\d",
    r"^\s*(?:руб|[кртк]\b|₽|тыс|млн)",
    r"^\s*(?:[.,]?\s*)(?:заб|беру|возьм|куп|даю|готов|отда|продад|уступ|смож)",
    r"^\s*[,.-]?\s*(?:дорог|много|не потян|не готов|не могу|слишком)",
    r"^\s*[,.-]?\s*(?:макс|край|потолок|мой бюджет)",
    r"^\s*(?:км|см|мм|м2|кв|кг|гб|год\w*|шт|раз\w*|час\w*|чел\w*|метр\w*|лет|дней|тонн\w*)\b|^\s*%",
    r"^\s*(?:залог|доплат|скидк|сброс|доставк|первый взнос)",
]
EDGES = [[re.compile(x, re.I) for x in group] for group in (LEFT_END, RIGHT_START)]


def local_terms(prefix, words, positions):
    for j, w in enumerate(words):
        yield prefix + w
        if len(w) > 4:
            yield prefix + "~" + w[:4]
        if j:
            yield prefix + words[j - 1] + "_" + w
        if j < positions:
            yield f"{prefix}{j}/{w[:5]}"
            if w.isalpha():
                for k in range(len(w) - 2):
                    yield prefix + "%" + w[k : k + 3]


def chat_document(chat, expanded):
    cues = TOPICS if expanded else BASIC
    parts = [chat.vertical]
    for m in chat.messages:
        side = "s/" if m["side"] else "b/"
        terms = [
            ("N" + str(min(len(w), 8))) if w.isdigit() else w[:6]
            for w in TOKEN.findall(HIDDEN.sub(" ", m["text"]).lower().replace("ё", "е"))
        ]
        parts.extend(side + t for t in terms)
        parts.extend(side + x + "_" + y for x, y in zip(terms, terms[1:]))
        parts.extend(side + "!" + k for k, p in cues.items() if p.search(m["text"]))
    return " ".join(parts)


def describe(chat, pool, expanded):
    cues = TOPICS if expanded else BASIC
    msgs = [m["text"].lower().replace("ё", "е") for m in chat.messages]
    sides = [m["side"] for m in chat.messages]
    words = [tokens(t) for t in msgs]
    topics = [{k for k, p in cues.items() if p.search(t)} for t in msgs]
    dialogue = {
        ("seller/" if sides[i] else "buyer/") + k
        for i, ts in enumerate(topics)
        for k in ts
    }
    n = len(msgs)
    ends = {}
    starts = Counter()
    for c in pool:
        ends[c.message_id, c.start] = c.end
        starts[c.message_id, c.start] += 1
    anchors = Counter(i for i, _ in starts)
    repeats = Counter(c.text for c in pool)
    all_amounts = {c.value for c in pool if c.value}
    for c in pool:
        i, a, b = c.key
        l, r = msgs[i][:a], msgs[i][b:]
        x = msgs[i][a:b]
        digits = re.sub(r"\D", "", x)
        more = msgs[i][b : ends[i, a]]
        prev = words[i - 1][-14:] if i else []
        after = words[i + 1][:14] if i + 1 < n else []
        before = tokens(l)[-14:][::-1]
        following = tokens(r)[:14]
        shape = re.sub(r"\d+", "N", x)
        tail = re.sub(r"\d+", "N", more)
        zeros = len(digits) - len(digits.rstrip("0"))
        magnitude = math.log1p(c.value or 0)
        features = dialogue.copy()
        for region, seq, width in [
            ("L/", before, 4),
            ("R/", following, 4),
            ("prev/", prev, 0),
            ("next/", after, 0),
        ]:
            features.update(local_terms(region, seq, width))
        features.update(
            [
                "form/" + shape,
                "left/" + l[-4:],
                "right/" + r[:4],
                "border/" + l[-1:] + "|" + r[:1],
                "tail/" + tail,
                "market/" + chat.vertical,
                chat.vertical + "/" + shape,
                "pair/" + " ".join(before[:2]) + "|" + " ".join(following[:2]),
            ]
        )
        numeric = [
            magnitude,
            len(digits),
            zeros,
            len(x),
            len(l),
            len(r),
            len(msgs[i]),
            n,
            i,
            n - i - 1,
            len(pool),
            len(starts),
            anchors[i],
            starts[i, a],
            repeats[c.text],
            c.value is None,
            not more,
            not l.strip(),
            not r.strip(),
            x.isdigit(),
            x.endswith("."),
            "?" in msgs[i],
            i > 0 and sides[i - 1],
            i + 1 < n and sides[i + 1],
            bool(l and l[-1].isalnum()),
            bool(r and r[0].isalnum()),
            any(s and x in t for t, s in zip(msgs[:i], sides[:i])),
            any(s and x in t for t, s in zip(msgs[i + 1 :], sides[i + 1 :])),
            bool(re.search(r"₽|руб|тыс|млн|[рктk]\.?$", x)),
            bool(re.search(r"/|сутки|месяц", x)),
        ]
        for v in ("Goods", "Realty", "Services", "Transport"):
            numeric.append(chat.vertical == v)
        for side, segment in enumerate((l, r)):
            for idx, rx in enumerate(EDGES[side]):
                hit = bool(rx.search(segment))
                numeric.append(hit)
                if hit:
                    tag = f"link{side}/{idx}"
                    features.update([tag, tag + chat.vertical, tag + str(not more)])
        if expanded:
            prev_s = next((msgs[j] for j in range(i - 1, -1, -1) if sides[j]), "")
            next_s = next((msgs[j] for j in range(i + 1, n) if sides[j]), "")
            for side, text in [("Q", prev_s), ("A", next_s)]:
                for word in tokens(text)[:10]:
                    features.add(side + "/" + word[:5])
            left_clause = re.split(r"[!?;\n]|\.\s+", l)[-1]
            right_clause = re.split(r"[!?;\n]|\.\s+", r)[0]
        for k, rx in cues.items():
            flags = [
                bool(rx.search(l[-65:])),
                bool(rx.search(r[:65])),
                i > 0 and k in topics[i - 1],
                i + 1 < n and k in topics[i + 1],
            ]
            numeric.extend(flags)
            if expanded:
                numeric.extend(
                    [
                        bool(rx.search(prev_s)),
                        bool(rx.search(next_s)),
                        bool(rx.search(left_clause[-32:])),
                        bool(rx.search(right_clause[:32])),
                    ]
                )
            for loc, flag in enumerate(flags):
                if flag:
                    features.add(f"t{loc}/{k}")
        if expanded:
            numeric.extend(
                [
                    bool(c.value and c.value == max(all_amounts)),
                    bool(c.value and c.value == min(all_amounts)),
                    bool(re.search(r"\bот\s*\d[^!?]{0,20}\bдо\s*$", l)),
                    bool(re.match(r"\s*(?:до|или|[-—–])\s*\d", r)),
                    bool(re.search(r"\d\s*(?:или|[-—–])\s*$", l)),
                    bool(re.search(r"\b(?:за|до|возьму|заберу)\s*$", l) and "?" in r),
                    bool(
                        re.match(r"\s*[xх*]\s*\d", r) or re.search(r"\d\s*[xх*]\s*$", l)
                    ),
                    bool(
                        re.search(r"\b(?:стоит|цена|за)\s*$", l)
                        and "check" in topics[i]
                    ),
                    bool(x in prev_s),
                    bool(x in next_s),
                    len(prev_s),
                    len(next_s),
                    len(l.strip()),
                    len(r.strip()),
                    len(left_clause),
                    len(right_clause),
                    len(digits) - zeros,
                    len(more),
                    len(all_amounts),
                    len(before),
                    len(following),
                    i / max(1, n - 1),
                ]
            )
        for j, value in enumerate(numeric[:30]):
            level = int(value) if j >= 15 or j in (1, 2) else int(2 * math.log1p(value))
            features.add(f"v{j}/{level}")
            if j < 3:
                features.add(f"{chat.vertical}/{j}/{level}")
        yield sorted(features), numeric


def response_features(chat, pool):
    from .candidates import NUMBER, normalize_price

    sides = [m["side"] for m in chat.messages]
    texts = [m["text"].lower().replace("ё", "е") for m in chat.messages]
    for c in pool:
        i, a, b = c.key
        prev = " ".join(t for j, t in enumerate(texts[:i]) if sides[j])[-300:]
        reply = " ".join(t for j, t in enumerate(texts) if i < j <= i + 3 and sides[j])[
            :250
        ]
        msg = texts[i]
        l, r = msg[:a], msg[b:]
        other = " ".join(t for j, t in enumerate(texts) if j != i and not sides[j])
        features = set()
        flags = []
        for prefix, context in [("before", prev), ("reply", reply), ("more", other)]:
            seq = tokens(context)
            for k, word in enumerate(seq[:12]):
                features.add(prefix + "=" + word[:4])
                if k < 5:
                    features.add(prefix + str(k) + "=" + word[:4])
            nums = [normalize_price(x) for x in re.findall(NUMBER, context)]
            ratios = []
            for x in nums:
                if x and c.value:
                    q = x / c.value
                    if q > 250:
                        q /= 1000
                    if q < 0.004:
                        q *= 1000
                    ratios.append(q)
            near = min(ratios, key=lambda q: abs(q - 1), default=0.0)
            flags.extend(
                [
                    len(seq),
                    len(nums),
                    near,
                    1 in ratios,
                    1 < near < 2,
                    0.5 < near < 1,
                    any(1 < q < 2 for q in ratios),
                    any(0.5 < q < 1 for q in ratios),
                    any(1.001 < q < 1.25 for q in ratios),
                    any(0.75 < q < 1 for q in ratios),
                    bool(
                        re.search(
                            r"\b(?:нет|не|неа|отказ|мало|маловато|низко|смешно|извините|проходите|спасибо|дороже|дешево|неинтересно)\b",
                            context,
                        )
                    ),
                    bool(
                        re.search(
                            r"без торга|цена оконч|торг|фиксир|ниже|миним|уступ|не отдам|максим|за эти|за такую|не готов|не продам|не пойдет|не интерес",
                            context,
                        )
                    ),
                    bool(
                        re.search(
                            r"в наличии|да есть|есть в|актуаль|да,? все|за штуку|указан|ошиб|в опис|за один|конечно|за комплект",
                            context,
                        )
                    ),
                    bool(
                        re.search(
                            r"сколько|предлож|ваш[аи]|бюджет|рассчитыв|хотите|готовы|варианты",
                            context,
                        )
                    ),
                    context.strip().rstrip(".,!")
                    in (
                        "да",
                        "нет",
                        "да есть",
                        "хорошо",
                        "здравствуйте",
                        "нет спасибо",
                    ),
                ]
            )
        shape = re.sub(r"\d+", "N", c.text.lower())
        form = re.sub(r"\d+", "N", l[-24:] + "|" + shape + "|" + r[:24])
        left = l.rstrip()
        right = r.lstrip()
        for source, z in [("x", form), ("r", reply[:50]), ("p", prev[-42:])]:
            for n in (3, 4):
                features.update(
                    source + "@" + z[k : k + n] for k in range(len(z) - n + 1)
                )
        for rx in [
            r"\bза\b",
            r"\bпо\b",
            r"подскаж|правильн|реально|все|цена|стоим|комплект|у вас|штук|актуаль|в наличии|только|кажд|продаете",
            r"заберу|отдадите|отдашь|уступ|можно|куплю|отдаете|согласны|готов|возьму|сегодня|приед|вечером|прямо сейчас|если|самовывоз",
            r"сколько|почему|чего|указан|ошиб|уточн|просто|написан|дешевле|в магазине|продают",
            r"\bли\b|\bили\b|\bвсе\b|\bэто\b|доставк|целиком|кажд|цена|за что|за обе|за два|вместе|только за|за все|всего",
            r"отдам|продам|купите|скуп|выкупаете|выкупите|выкупаете|заберете|предлагали|уже купил|покупал|предложили",
        ]:
            flags.extend(
                [bool(re.search(rx, part)) for part in (left[-40:], right[:40], other)]
            )
        flags.extend(
            [
                bool(re.search(r"\bза$", left) and right.startswith("?")),
                bool(re.search(r"за\s*$", left) and not right.strip("?!., ")),
                "?" in reply,
                "?" in prev,
                "?" in l,
                "?" in r,
                len([p for p in pool if p.message_id != i and p.text != c.text]),
                bool(re.search(r"т\.\s*р\.$", shape)),
                len(shape),
                len(other),
                len(reply),
                len(prev),
            ]
        )
        yield features, flags
