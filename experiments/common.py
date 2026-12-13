import csv
import json
from pathlib import Path


def write_json(path: Path, value: dict | list) -> None:
    """Save a readable experiment artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """Write flat records with a stable header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def number(value, spec=".2%"):
    return format(value, spec).replace(",", " ").replace(".", ",")


def write_report(folder, title, intro, headings, rows, summary):
    lines = [
        f"# {title}",
        "",
        intro,
        "",
        "| " + " | ".join(headings) + " |",
        "|---|" + "---:|" * (len(headings) - 1),
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
        summary,
        "",
        f"![{title}](results.png)",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
