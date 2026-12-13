"""Rebuild historical comparisons from local reports, without inference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data/llm"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def models(source):
    rows = [
        r
        for r in read(source / "research/experiments.csv")
        if r["mode"] in ("extract", "hybrid", "strict")
        and not r["id"].startswith("smoke")
    ]
    known = {r["id"] for r in rows}
    for path in sorted(source.glob("*/*/report.json")):
        stage = path.parent.parent.name
        if (
            stage not in ("research", "round2", "round3")
            or path.parent.name in known
            or "test" in path.parent.name
        ):
            continue
        d = json.loads(path.read_text())
        c = d.get("config", {})
        if (
            d.get("status") != "complete"
            or d.get("macro_f1") is None
            or c.get("smoke")
            or not c.get("id")
        ):
            continue
        if stage == "research" and c.get("mode") != "extract":
            continue
        r = {
            k: d.get(k)
            for k in (
                "chats",
                "completed",
                "status",
                "macro_f1",
                "requests",
                "prompt_tokens",
                "completion_tokens",
                "reasoning_tokens",
                "total_tokens",
                "average_latency",
                "p95_latency",
                "invalid_responses",
            )
        }
        r.update(
            id=c["id"],
            dataset=c["dataset"],
            stage=stage,
            mode=c.get("mode", "cascade"),
            model=c.get("model", c.get("primary", c.get("fast_checkpoint"))),
            prompt=c.get("prompt", c.get("slow_prompt")),
            no_reasoning=c.get("no_reasoning"),
            output_cap=c.get("cap"),
            pipeline_cost_rub=d.get("billed"),
            settings=json.dumps(
                {k: v for k, v in c.items() if "sha256" not in k}, ensure_ascii=False
            ),
        )
        rows.append(r)
    return rows


def archive(name, importer):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--import-from", type=Path, help="Directory of private historical run records"
    )
    source = parser.parse_args().import_from
    path = DATA / (name + ".csv")
    if source:
        rows = importer(source)
        fields = list(
            dict.fromkeys(
                k
                for r in rows
                for k in r
                if k != "predictions" and any(x.get(k) not in ("", None) for x in rows)
            )
        )
        DATA.mkdir(exist_ok=True, parents=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return read(path)


def comparison(folder, title, labels, rows, metrics, notes):
    fig = Figure(figsize=(13, 7.8), layout="constrained")
    fig.suptitle(title, fontsize=16, weight="bold")
    table = []
    for ax, (field, caption, mult, fmt) in zip(fig.subplots(2, 2).flat, metrics):
        vals = [float(r[field]) * mult if r[field] else np.nan for r in rows]
        display = [format(v, fmt) if np.isfinite(v) else "—" for v in vals]
        table.append(display)
        bars = ax.barh(
            labels,
            np.nan_to_num(vals),
            height=0.65,
            color=[
                "#147d77"
                if "3.7 Flash · off" in l or v > 0 and field == "macro_f1_delta"
                else "#47769e"
                if v >= 0
                else "#b75031"
                for l, v in zip(labels, vals)
            ],
        )
        ax.bar_label(bars, labels=display, padding=4, size=9)
        ax.invert_yaxis()
        ax.margins(x=0.23)
        ax.set_title(caption, loc="left", size=11, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
        ax.set_xticks([])
    fig.savefig(folder / "results.png", dpi=155)
    lines = [
        "# " + title,
        "",
        "| Configuration | " + " | ".join(k[1] for k in metrics) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in zip(labels, *table)]
    lines.extend(
        [
            "",
            notes,
            "",
            "Historical pipeline totals include recorded retries. Missing values are unavailable. Shared calls must not be added across runs.",
        ]
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n")


RESOURCES = [
    ("macro_f1", "Macro-F1, %", 100, ".2f"),
    ("total_tokens", "Tokens", 1, ".0f"),
    ("pipeline_cost_rub", "Cost (RUB)", 1, ".3f"),
    ("p95_latency", "P95 (s)", 1, ".2f"),
]


if __name__ == "__main__":
    data = archive("model_comparison", models)
    by_id = {r["id"]: r for r in data}
    selected = {
        "r2_qwen35_think_dev": "Qwen4 35B · think",
        "baseline_dev": "Qwen 3.7 Flash · think",
        "qwen37_free_fast_dev": "Qwen 3.7 Flash · off",
        "r2_qwen38_dev": "Qwen 3.8 Flash",
        "r2_glm_dev": "GLM 5.3 Flash",
        "r2_deepseek_dev": "DeepSeek Flash",
        "qwen35_free_dev": "Qwen4 35B · off",
        "r2_gemma_dev": "Gemma 26B",
        "r2_qwen35flash_dev": "Qwen 3.5 Flash",
    }
    rows = [by_id[k] for k in selected]
    details = [
        "| Model | Prompt | Output cap | no_reasoning | Requests | Mean (s) |",
        "|---|---|---:|---|---:|---:|",
    ]
    for label, r in zip(selected.values(), rows):
        details.append(
            f"| {label} | {r['prompt']} | {r['output_cap']} | {r['no_reasoning']} | {r['requests']} | {float(r['average_latency']):.2f} |"
        )
    comparison(
        HERE,
        "Price extraction on dev300  /  300 dialogues",
        list(selected.values()),
        rows,
        RESOURCES,
        "\n".join(details)
        + f"""

Qwen 3.7 Flash with reasoning disabled and the lower cap traded 0.75 pp for a reduction in P95 from 18.23 s to 1.51 s. DeepSeek was cheaper but 2.18 pp behind. Qwen4 35B with reasoning was 1.42 pp ahead with 4.35 s P95.

On 3,621 Validation dialogues standalone fast Qwen 3.7 Flash scored 82.23% versus 85.82% for Qwen4 35B with reasoning. Local voting scored 87.59% at 13.41 RUB. A guarded cascade with local NONE and Flash first matched that result at 9.52 RUB.

The aggregate CSV contains {len(data)} configurations, including extraction, prompting and cascade variants. These estimates concern their original input conditions. [Research guide](../../../docs/llm_research/README.md).""",
    )
