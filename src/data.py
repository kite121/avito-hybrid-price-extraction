import csv
import json
from pathlib import Path


def read_predictions(path: Path):
    """Stream Stage 0 CSV rows without coercing IDs or price strings to numbers."""
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            for key in ("row_index", "fold", "group_id"):
                if key in row:
                    row[key] = int(row[key])
            for key in ("chat_probability", "threshold", "decision_score"):
                row[key] = float(row[key]) if row[key] else None
            row["proposed_price"] = row["proposed_price"] or None
            for key in ("candidates", "quotes"):
                row[key] = json.loads(row[key])
            yield row
