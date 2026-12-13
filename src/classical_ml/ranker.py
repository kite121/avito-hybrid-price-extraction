"""Grouped stacking and pairwise evidence within one buyer dialogue."""

from dataclasses import dataclass
from itertools import chain
from math import log1p

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from .candidates import price_candidates
from .features import TOPICS, chat_document, describe, response_features, tokens


def competition(pool, scores):
    """Use the best competitors for a span, a different price and a different turn."""
    out = []
    order = np.argsort(-scores, kind="stable")
    amount = np.array([log1p(c.value or 0.0) for c in pool])
    for j, c in enumerate(pool):
        best = [-15.0] * 10
        rank = 0
        for h in order:
            if j == h:
                continue
            d = pool[h]
            val = scores[h]
            if val > scores[j]:
                rank += 1
            same_start = (c.message_id, c.start) == (d.message_id, d.start)
            if same_start:
                ix = 0 if c.end < d.end else 1
            elif c.text == d.text:
                ix = 2
            else:
                ix = 3 if c.message_id == d.message_id else 4
                best[5 + int(h > j)] = max(best[5 + int(h > j)], val)
                level = 7 + int(np.sign(amount[h] - amount[j])) + 1
                best[level] = max(best[level], val)
            best[ix] = max(best[ix], val)
        rivals = max(best[3:5])
        out.append(
            [
                rank,
                scores[j] - max(best),
                scores[j] - rivals,
                scores[j] - max(best[:2]),
                j,
                len(pool) - 1 - j,
                *best,
            ]
        )
    return out


@dataclass
class Batch:
    pools: list
    dense: np.ndarray
    sparse: object
    groups: np.ndarray
    documents: list


def prepare(chats, model, fit=False):
    pools = [price_candidates(c) for c in chats]
    dense = []

    def terms():
        for chat, pool in zip(chats, pools):
            trade = response_features(chat, pool) if model.get("specialist") else None
            for lexical, row in describe(chat, pool, model["expanded"]):
                if trade is not None:
                    extra, values = next(trade)
                    lexical += sorted(extra)
                    row.extend(values)
                dense.append(row)
                yield lexical

    if fit:
        model["words"] = CountVectorizer(
            analyzer=list, min_df=2, binary=True, dtype=np.float32
        )
    bow = model["words"]
    ids = np.repeat(np.arange(len(pools)), [len(p) for p in pools])
    sparse = (
        bow.fit_transform(terms())
        if fit
        else (bow.transform(terms()) if len(ids) else None)
    )
    return Batch(
        pools,
        np.asarray(dense, dtype=np.float32),
        sparse,
        ids,
        [chat_document(c, model["expanded"]) for c in chats],
    )


def tree_input(batch, logits, selector):
    context = []
    offset = 0
    for pool in batch.pools:
        if pool:
            context.extend(competition(pool, logits[offset : offset + len(pool)]))
            offset += len(pool)
    return np.column_stack(
        [logits, context, batch.dense, selector.transform(batch.sparse).toarray()]
    ).astype(np.float32)


def fit_stack(chats, groups, params, expanded, specialist=False):
    model = {"expanded": expanded, "specialist": specialist}
    batch = prepare(chats, model, True)
    y = np.array(
        [c.text == chat.target for chat, pool in zip(chats, batch.pools) for c in pool]
    )
    oof = np.zeros(len(y))

    def linear():
        return LogisticRegression(**params["candidate_linear"])

    for tr, va in GroupKFold(n_splits=4).split(batch.sparse, y, groups[batch.groups]):
        estimator = linear().fit(batch.sparse[tr], y[tr])
        oof[va] = estimator.decision_function(batch.sparse[va])
    model["lr"] = linear().fit(batch.sparse, y)
    k = min(batch.sparse.shape[1], params["selector"]["k"])
    model["select"] = SelectKBest(chi2, k=k).fit(batch.sparse, y)
    x = tree_input(batch, oof, model["select"])
    tfidf = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    model["chat"] = LogisticRegression(**params["chat_linear"]).fit(
        tfidf.fit_transform(batch.documents), [r.target != "NONE" for r in chats]
    )
    model["tfidf"] = tfidf
    return model, x, y


def score_inputs(chats, model):
    batch = prepare(chats, model)
    support = model["chat"].predict_proba(model["tfidf"].transform(batch.documents))[
        :, 1
    ]
    if len(batch.groups) == 0:
        return batch.pools, support, np.array([]), None
    logits = model["lr"].decision_function(batch.sparse)
    return (
        batch.pools,
        support,
        expit(logits),
        tree_input(batch, logits, model["select"]),
    )


def encode(role, text):
    sequence = tokens(text)
    for k in (1, 2, 3):
        for j in range(len(sequence) - k + 1):
            yield role + "=".join(w[:5] for w in sequence[j : j + k])
    for key, rx in TOPICS.items():
        if rx.search(text):
            yield role + "!" + key
    for word in sequence:
        if len(word) >= 4:
            for start in range(len(word) - 2):
                yield role + "%" + word[start : start + 3]


def document(chat, i):
    before = chat.messages[:i]
    after = chat.messages[i + 1 :]
    msg = chat.messages[i]["text"]
    prev = next((m["text"] for m in reversed(before) if m["side"]), "")
    reply = next((m["text"] for m in after if m["side"]), "")
    other = " ".join(m["text"] for m in chain(before, after) if not m["side"])
    middle = list(encode("m/", msg))
    hints = [chat.vertical, "position" + str(min(i, 5)), "response" + str(bool(reply))]
    hints.extend(chat.vertical + "/" + w for w in middle if "%" not in w)
    return " ".join(
        chain(
            hints,
            middle,
            encode("q/", prev[-180:]),
            encode("a/", reply[:180]),
            encode("b/", other[:180]),
        )
    )


def turn_data(chats, rows):
    for chat, r in zip(chats, rows, strict=True):
        indices = sorted({c.message_id for c in r})
        for i in indices:
            yield document(chat, i)


def train_turns(chats, rows):
    y = [
        c.target != "NONE" and c.target in c.messages[i]["text"]
        for c, r in zip(chats, rows, strict=True)
        for i in sorted({p.message_id for p in r})
    ]
    classifier = make_pipeline(
        TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        ),
        LogisticRegression(solver="liblinear", C=12.0, random_state=42, max_iter=150),
    )
    return classifier.fit(turn_data(chats, rows), y)


def score_turns(model, chats, rows):
    docs = list(turn_data(chats, rows))
    logits = iter(model.decision_function(docs) if docs else [])
    return [
        {i: float(next(logits)) for i in sorted({p.message_id for p in r})}
        for r in rows
    ]
