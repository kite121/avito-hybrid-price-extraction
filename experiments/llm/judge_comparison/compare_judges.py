"""Compare archived runs without any provider requests."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from experiments.llm.model_comparison.compare_models import archive, read, comparison


if __name__ == "__main__":
    rows = archive(
        "judge_comparison",
        lambda source: read(source / "research/judge_comparison.csv"),
    )
    labels = [
        r["id"]
        .replace("archive_", "")
        .replace("-judge", "")
        .replace("judge_", "Gemma ")
        for r in rows
    ]
    metrics = [
        ("macro_f1_delta", "Macro-F1 change (pp)", 100, "+.2f"),
        ("fixed", "Fixed", 1, ".0f"),
        ("harmed", "Harmed", 1, ".0f"),
        ("additional_rub", "Extra cost (RUB)", 1, ".3f"),
    ]
    details = [
        "| Judge | Sample | Before (%) | After (%) | Extra tokens | Chain cost (RUB) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, r in zip(labels, rows):
        cost = f"{float(r['pipeline_cost_rub']):.3f}" if r["pipeline_cost_rub"] else "—"
        details.append(
            f"| {label} | {r['dataset']} | {100 * float(r['baseline_f1']):.2f} | {100 * float(r['macro_f1']):.2f} | {r['additional_tokens']} | {cost} |"
        )
    comparison(
        HERE,
        "Second opinion on Qwen4 35B  /  pilot50 and dev300",
        labels,
        rows,
        metrics,
        "\n".join(details)
        + """

The first five rows share an original pilot of 50 examples. Gemma 26B gained two fixes and introduced one error. On the faster primary configuration, all three Gemma prompts lost quality on pilot50. On dev300, v02 gained 0.42 pp for 218,487 extra tokens and 0.812 RUB. The final pipeline omits this stage.""",
    )
