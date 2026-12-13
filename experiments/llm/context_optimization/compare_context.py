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
        "full_pilot_matched": "Qwen 3.7 · весь диалог",
        "context_rules": "Qwen 3.7 · отбор по правилам",
        "qwen35_free": "Qwen4 35B · весь диалог",
        "a_qwen35_rules": "Qwen4 35B · отбор по правилам",
        "a_qwen35_ministral": "Qwen4 35B · Ministral 3B",
    }
    rows = [by_id[k] for k in names]
    comparison(
        HERE,
        "Какие сообщения передавать модели",
        list(names.values()),
        rows,
        RESOURCES,
        "На 50 диалогах отбор по правилам сохранил качество Qwen 3.7 Flash, но снизил Macro-F1 Qwen4 35B на 5,77 процентного пункта.\n\nMinistral 3B сохранила все 25 эталонных цитат. Однако с учётом самого отбора расход вырос с 41 852 до 48 935 токенов. Поэтому для проверки передаём весь диалог. Стоимость указана за 50 диалогов.",
    )
