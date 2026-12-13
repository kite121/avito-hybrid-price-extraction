"""Сравнение моделей по сохранённым результатам без новых запросов."""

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
        "--import-from",
        type=Path,
        help="Папка с сохранёнными результатами экспериментов",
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
        display = [
            format(v, fmt).replace(".", ",") if np.isfinite(v) else "—" for v in vals
        ]
        table.append(display)
        bars = ax.barh(
            labels,
            np.nan_to_num(vals),
            height=0.65,
            color=[
                "#147d77"
                if "3.7 Flash · без рассуждений" in l
                or v > 0
                and field == "macro_f1_delta"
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
        "| Вариант | " + " | ".join(k[1] for k in metrics) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in zip(labels, *table)]
    lines.extend(
        [
            "",
            notes,
            "",
            f"![{title}](results.png)",
        ]
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n")


RESOURCES = [
    ("macro_f1", "Macro-F1, %", 100, ".2f"),
    ("total_tokens", "Токены", 1, ".0f"),
    ("pipeline_cost_rub", "Стоимость, ₽", 1, ".3f"),
    ("p95_latency", "Время 95% запросов, с", 1, ".2f"),
]


if __name__ == "__main__":
    data = archive("model_comparison", models)
    by_id = {r["id"]: r for r in data}
    selected = {
        "r2_qwen35_think_dev": "Qwen4 35B · с рассуждениями",
        "baseline_dev": "Qwen 3.7 Flash · с рассуждениями",
        "qwen37_free_fast_dev": "Qwen 3.7 Flash · без рассуждений",
        "r2_qwen38_dev": "Qwen 3.8 Flash",
        "r2_glm_dev": "GLM 5.3 Flash",
        "r2_deepseek_dev": "DeepSeek Flash",
        "qwen35_free_dev": "Qwen4 35B · без рассуждений",
        "r2_gemma_dev": "Gemma 26B",
        "r2_qwen35flash_dev": "Qwen 3.5 Flash",
    }
    rows = [by_id[k] for k in selected]
    comparison(
        HERE,
        "Поиск цены на 300 диалогах",
        list(selected.values()),
        rows,
        RESOURCES,
        "Лучшее качество показала Qwen4 35B с рассуждениями. Для повторной проверки выбрали Qwen 3.7 Flash без рассуждений. Она уступила лидеру 1,42 процентного пункта и отвечала быстрее.\n\nСтоимость приведена за всю выборку с учётом повторных запросов. В последнем столбце указано время, за которое завершились 95% запросов.",
    )
