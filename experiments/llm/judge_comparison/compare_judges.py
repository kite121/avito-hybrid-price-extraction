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
    models = {
        "archive_claude-haiku-5.5": "Claude Haiku 5.5",
        "archive_deepseek-flash-judge": "DeepSeek Flash",
        "archive_gemma-4-26b": "Gemma 4 26B",
        "archive_glm-5.3-flash": "GLM 5.3 Flash",
        "archive_qwen-35b-judge": "Qwen4 35B",
    }
    by_id = {r["id"]: r for r in rows}
    metrics = [
        ("macro_f1_delta", "Изменение Macro-F1, п. п.", 100, "+.2f"),
        ("fixed", "Исправлено ошибок", 1, ".0f"),
        ("harmed", "Испорчено ответов", 1, ".0f"),
        ("additional_tokens", "Дополнительные токены", 1, ".0f"),
    ]
    comparison(
        HERE,
        "Помогает ли повторная проверка ответа Qwen4 35B",
        list(models.values()),
        [by_id[key] for key in models],
        metrics,
        "На 50 диалогах только Gemma улучшила результат. Три другие инструкции для неё на такой же выборке снизили Macro-F1 на 1,67–4,77 процентного пункта.\n\nНа 300 диалогах Gemma исправила три ошибки и испортила один ответ. Прирост составил 0,42 процентного пункта за 218 487 дополнительных токенов. В итоговой системе решение о замене принимает CatBoost.",
    )
