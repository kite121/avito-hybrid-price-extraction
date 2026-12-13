"""Compare archived runs without any provider requests."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from experiments.llm.model_comparison.compare_models import (
    archive,
    read,
    comparison,
    RESOURCES,
)


if __name__ == "__main__":
    data = archive(
        "context_comparison",
        lambda source: (
            read(source / "research/context_comparison.csv")
            + read(source / "research/extractor_model_comparison.csv")
        ),
    )
    by_id = {r["id"]: r for r in data}
    names = {
        "full_pilot_matched": "3.7 · full",
        "context_rules": "3.7 · rules",
        "qwen35_free": "35B · full",
        "a_qwen35_rules": "35B · rules",
        "a_qwen35_ministral": "35B · Ministral 3B",
    }
    rows = [by_id[k] for k in names]
    details = [
        "| Configuration | Main input | Selector tokens | Requests | Mean (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, r in zip(names.values(), rows):
        details.append(
            f"| {label} | {r['main_input_tokens']} | {r['extractor_tokens']} | {r['requests']} | {float(r['average_latency']):.2f} |"
        )
    comparison(
        HERE,
        "End-to-end context selection  /  pilot50, 50 dialogues",
        list(names.values()),
        rows,
        RESOURCES,
        "\n".join(details)
        + """

Rules saved 8,901 tokens with unchanged Qwen 3.7 Flash quality in the reasoning configuration. With Qwen4 35B, the same policy saved 4,503 tokens but lost 5.77 pp. Ministral kept 25 of 25 labeled quotes. The selected-input chain consumed 38,401 main tokens and 10,534 selector tokens. The final reviewer uses full context.

Separate selector-only trials are listed in the aggregate CSV. On eight examples Gemma 3 4B had two malformed answers and Ministral had none. Running Ministral alone on all 50 cost 21,673 tokens. This separate run is excluded from chain costs.""",
    )
