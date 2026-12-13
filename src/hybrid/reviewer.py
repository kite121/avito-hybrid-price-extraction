"""Review classical predictions using the existing callable LLM client."""

import json
from time import perf_counter

from ..llm import LLMClient


MODEL = "qwen/qwen3.7-flash"
ENDPOINT = "https://routerai.ru/api/v1/chat/completions"
MAX_OUTPUT = 48
PROMPTS = {
    "L01": "independent_extraction",
    "L02": "candidate_extraction",
    "L03": "prediction_review",
}


def reviewer_client(env_path):
    """Use only the authorized RouterAI endpoint without automatic resubmission."""
    client = LLMClient.from_env(env_path, model=MODEL)
    if client.url != ENDPOINT or not client.api_key:
        raise ValueError("RouterAI endpoint and API key required")
    client.temperature = 0.0
    client.max_tokens = MAX_OUTPUT
    client.json_mode = True
    client.reasoning_enabled = False
    client.retry = False
    return client


def reviewer_messages(experiment, prompt, messages, quotes, prediction):
    """Whitelist inputs so row IDs, labels and router diagnostics stay local."""
    if experiment not in PROMPTS:
        raise ValueError(experiment)
    data = {"dialogue": [["s" if m["side"] else "b", m["text"]] for m in messages]}
    if experiment != "L01":
        data["candidates"] = list(dict.fromkeys(c["text"] for c in quotes))
    if experiment == "L03":
        data["prediction"] = prediction
    return [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        },
    ]


def validate_review(raw, messages, prediction):
    """Return the usable price and the reason for any fallback."""
    try:
        response = json.loads(raw)
    except (ValueError, TypeError):
        return prediction, "invalid_json"
    if (
        not isinstance(response, dict)
        or set(response) != {"price"}
        or not isinstance(response["price"], str)
    ):
        return prediction, "invalid_format"
    price = response["price"]
    if price == "NONE":
        return price, ""
    if price.strip() and any(not m["side"] and price in m["text"] for m in messages):
        return price, ""
    return prediction, "invalid_buyer_span"


def review_once(client, request, messages, prediction):
    """Make one request, preserving the raw response and reported usage."""
    start = perf_counter()
    raw = client(request)
    elapsed = perf_counter() - start
    usage = client.last_usage
    price, error = validate_review(raw, messages, prediction)
    return dict(
        raw_response=raw,
        validated_prediction=price,
        invalid_reason=error,
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        reasoning_tokens=(usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
        cost_rub=usage.get("cost"),
        latency_s=round(elapsed, 6),
        response_id=client.last_response_id,
    )


def load_prompts(root, cfg):
    from hashlib import sha256

    prompts = {
        v: (root / path).read_text(encoding="utf-8").strip()
        for v, path in cfg["prompts"].items()
    }
    if {v: sha256(t.encode()).hexdigest() for v, t in prompts.items()} != cfg[
        "prompt_sha256"
    ]:
        raise ValueError("Incompatible prompt files")
    return prompts


def request_key(prompt, row, experiment="L03"):
    """Match the Stage 4 cache, including structured inputs and decoding settings."""
    from hashlib import sha256

    if isinstance(prompt, dict):
        prompt = prompt[row["vertical"]]
    request = reviewer_messages(
        experiment,
        prompt.strip(),
        row["messages"],
        row["candidates"],
        row["prediction"],
    )
    digest = sha256(
        json.dumps([MODEL, False, 0, MAX_OUTPUT, request], ensure_ascii=False).encode()
    ).hexdigest()
    return digest, request


def review_cache(paths):
    import csv

    cache = {}
    for path in paths:
        if path.exists():
            with path.open(encoding="utf-8", newline="") as stream:
                for r in csv.DictReader(stream):
                    key = r.get("request_hash")
                    if key and r.get("raw_response") and not r.get("api_error"):
                        if key not in cache or r.get("cached") == "0":
                            cache[key] = r
    return cache


def review_batch(
    jobs,
    path,
    source_paths,
    env,
    *,
    live=False,
    workers=20,
    limit=0.0,
    validator=validate_review,
):
    """Append completed responses immediately. A job is (variant, prompt, row, phase)."""
    import csv
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from copy import copy
    from threading import local
    from time import time
    from urllib.request import urlopen

    cache = review_cache([*source_paths, path])
    existing = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            existing = {
                (r["experiment"], int(r["row_index"])): r["request_hash"]
                for r in csv.DictReader(f)
                if r.get("request_hash")
            }
    pending = defaultdict(list)
    for k, prompt, r, phase in jobs:
        digest, req = request_key(prompt, r, k if k in PROMPTS else "L03")
        ident = (k, r["row_index"])
        if ident in existing:
            if existing[ident] != digest:
                raise ValueError(f"Cache input mismatch {ident}")
            continue
        pending[digest].append((k, r, phase, req))
    missing = [d for d in pending if d not in cache]
    size = [m["content"] for d in missing for m in pending[d][0][3]]
    n = len(missing)

    def estimate(tariff):
        a, b = tariff
        return (
            a * (sum(map(len, size)) / 2.5 + 25 * n) + b * 16 * n,
            a * (sum(len(t.encode()) for t in size) + 128 * n) + b * MAX_OUTPUT * n,
        )

    rates = (3.2289543e-6, 1.39921353e-5)
    if live and n:
        base = reviewer_client(env)
        with urlopen(
            "https://routerai.ru/api/v1/models", context=base._ssl_context, timeout=20
        ) as res:
            price = next(
                v["pricing"] for v in json.load(res)["data"] if v["id"] == MODEL
            )
        rates = float(price["prompt"]), float(price["completion"])
    cost, reserve = estimate(rates)
    print(
        f"{path.name}: {len(jobs)} rows, {n} new calls, ~{cost:.3f} RUB, byte reserve {reserve:.3f}",
        flush=True,
    )
    if not live:
        return 0.0
    if n and cost > limit:
        raise ValueError("Insufficient authorized budget for this batch")
    fields = [
        "split",
        "pilot",
        "api_error",
        "experiment",
        "row_index",
        "chat_id",
        "vertical",
        "phase",
        "prediction",
        "target",
        "request_hash",
        "raw_response",
        "validated_prediction",
        "invalid_reason",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "cost_rub",
        "latency_s",
        "response_id",
        "cached",
        "start_time",
        "end_time",
    ]
    tls = local()

    def send(d):
        if not hasattr(tls, "client"):
            tls.client = copy(base)
            tls.client.stats = base.stats.copy()
        _, r, _, req = pending[d][0]
        start = time()
        result = review_once(tls.client, req, r["messages"], r["prediction"])
        result.update(start_time=start, end_time=time())
        return result

    def append(d, answer, hit):
        for j, (k, r, phase, _) in enumerate(pending[d]):
            raw = answer["raw_response"]
            value, error = validator(raw, r["messages"], r["prediction"])
            item = {key: answer.get(key, "") for key in fields}
            item.update(
                split=r.get("split", phase),
                pilot=int(phase == "pilot"),
                api_error="",
                experiment=k,
                row_index=r["row_index"],
                chat_id=r["chat_id"],
                vertical=r["vertical"],
                phase=phase,
                prediction=r["prediction"],
                target=r.get("target", ""),
                request_hash=d,
                validated_prediction=value,
                invalid_reason=error,
                cached=int(hit or j > 0),
            )
            writer.writerow(item)
        stream.flush()

    path.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not stream.tell():
            writer.writeheader()
        for d in pending:
            if d in cache:
                append(d, cache[d], True)
        spent = 0.0
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(0, n, workers * 6):
                chunk = missing[offset : offset + workers * 6]
                upper = sum(
                    rates[0]
                    * (128 + sum(len(m["content"].encode()) for m in pending[d][0][3]))
                    + rates[1] * MAX_OUTPUT
                    for d in chunk
                )
                if spent + upper > limit:
                    raise RuntimeError("Insufficient reserve for the next chunk")
                futures = {pool.submit(send, d): d for d in chunk}
                for future in as_completed(futures):
                    d = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        failed.append(
                            (
                                pending[d][0][1]["row_index"],
                                type(exc).__name__,
                                getattr(exc, "code", None),
                            )
                        )
                        continue
                    append(d, result, False)
                    spent += float(result["cost_rub"] or 0.0)
                    if result["cost_rub"] is None or result["reasoning_tokens"]:
                        failed.append(("usage", d[:8]))
                print(
                    f"{offset + len(chunk)}/{n}, {spent:.4f} RUB, {perf_counter() - start:.1f}s, failures={failed[:5]}",
                    flush=True,
                )
                if spent >= limit or len(failed) >= 4:
                    break
    if failed or spent >= limit and n:
        raise RuntimeError(
            f"Check incomplete requests against billing before resuming: {failed[:6]}"
        )
    return spent
