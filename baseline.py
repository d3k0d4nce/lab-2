"""Базовый пороговый детектор аномалий.

Идея простая и не требует обучения сложной модели:

1. Для каждой точки смотрим, насколько она отличается от типичного
   значения в этот же час в предыдущие 7 дней (сезонный признак).
2. Отдельно смотрим, насколько текущий уровень отличается от обычного
   уровня ряда (признак уровня).
3. Берём худшее из двух отклонений — это score.
4. Тревога ставится, только если score >= 0.6 И значение вышло из
   нормального диапазона, найденного по нормальным обучающим точкам.

Проверка нормального диапазона убирает ложные срабатывания: если
температура обычная, система молчит, даже когда score немного вырос.
Порог 0.6 взят из предыдущего эксперимента и не подбирается по тесту.

Для демонстрации трёх действий дежурного используем два уровня:
  не тревога             -> НАБЛЮДАТЬ
  0.6 <= score < 1.2     -> ПРОВЕРИТЬ
  score >= 1.2           -> РЕАГИРОВАТЬ
Уровень 1.2 — учебная эвристика (двукратный запас над порогом тревоги),
а не промышленный норматив.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from features import build_features, fit_context

TRAIN_PATH = Path("results/train.csv")
TEST_PATH = Path("results/test.csv")
OUTPUT_PATH = Path("results/test_predictions.csv")
METRICS_PATH = Path("results/baseline_metrics.md")

THRESHOLD = 0.6
INCIDENT_THRESHOLD = 1.2
NORMAL_LOW_PERCENTILE = 1
NORMAL_HIGH_PERCENTILE = 99


def main():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Не найдены results/train.csv и results/test.csv. "
            "Сначала выполните: python labels.py и python split.py"
        )

    train = pd.read_csv(TRAIN_PATH, parse_dates=["timestamp"])
    test = pd.read_csv(TEST_PATH, parse_dates=["timestamp"])

    train = train.sort_values("timestamp").reset_index(drop=True)
    test = test.sort_values("timestamp").reset_index(drop=True)

    train_len = len(train)
    full = pd.concat([train, test], ignore_index=True)
    full = full.sort_values("timestamp").reset_index(drop=True)

    series = full["value"].astype(float)
    values = series.to_numpy(dtype=float)
    labels = full["is_anomaly"].to_numpy(dtype=int)
    timestamps = full["timestamp"]

    # Масштаб признаков настраиваем только на нормальных точках,
    # которые идут до первой размеченной аномалии.
    first_anomaly = int(np.argmax(labels == 1))
    fit_mask = np.zeros(len(full), dtype=bool)
    fit_mask[:first_anomaly] = labels[:first_anomaly] == 0

    differences = timestamps.diff().dt.total_seconds()
    positive = differences[differences > 0]
    if positive.empty:
        raise ValueError("Не удалось определить шаг временного ряда.")
    step_seconds = int(round(positive.median()))

    context = fit_context(series, step_seconds, fit_mask)
    features = build_features(series, context)

    score = np.maximum(
        features["z_seas"].abs().to_numpy(),
        features["z_level"].abs().to_numpy(),
    )

    normal_values = values[:first_anomaly][fit_mask[:first_anomaly]]
    normal_low, normal_high = np.percentile(
        normal_values,
        [NORMAL_LOW_PERCENTILE, NORMAL_HIGH_PERCENTILE],
    )

    test_score = score[train_len:]
    test_values = values[train_len:]
    test_y = labels[train_len:]
    outside_normal = (test_values < normal_low) | (test_values > normal_high)
    test_prediction = ((test_score >= THRESHOLD) & outside_normal).astype(int)

    matrix = confusion_matrix(test_y, test_prediction, labels=[0, 1])

    print("БАЗОВЫЙ ДЕТЕКТОР: СЕЗОННЫЙ Z-SCORE + УРОВЕНЬ")
    print(f"Порог тревоги: {THRESHOLD}")
    print(f"Нормальный диапазон (1-99%): {normal_low:.2f} ... {normal_high:.2f}")
    print(f"Шаг ряда: {step_seconds} секунд")
    print(f"Точек до первой аномалии (настройка масштаба): {first_anomaly}")

    print("\nМатрица ошибок (строки — правда, столбцы — прогноз):")
    print(matrix)
    print("           прогноз: норма   прогноз: аномалия")
    print(f"норма          {matrix[0, 0]:6d}            {matrix[0, 1]:6d}")
    print(f"аномалия       {matrix[1, 0]:6d}            {matrix[1, 1]:6d}")

    print("\nОтчёт о качестве:")
    print(classification_report(
        test_y,
        test_prediction,
        labels=[0, 1],
        target_names=["Норма", "Аномалия"],
        zero_division=0,
    ))

    accuracy = accuracy_score(test_y, test_prediction)
    precision = precision_score(test_y, test_prediction, zero_division=0)
    recall = recall_score(test_y, test_prediction, zero_division=0)
    f1 = f1_score(test_y, test_prediction, zero_division=0)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")

    output = full.iloc[train_len:].copy()
    output["anomaly_score"] = test_score
    output["prediction"] = test_prediction

    output["action"] = np.select(
        [
            test_prediction == 0,
            test_score < INCIDENT_THRESHOLD,
        ],
        ["НАБЛЮДАТЬ", "ПРОВЕРИТЬ"],
        default="РЕАГИРОВАТЬ",
    )

    action_counts = output["action"].value_counts()
    print("\nДействия дежурного на тестовой выборке:")
    for action in ["НАБЛЮДАТЬ", "ПРОВЕРИТЬ", "РЕАГИРОВАТЬ"]:
        print(f"  {action}: {int(action_counts.get(action, 0))}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    report = f"""# Оценка базового детектора

- Порог тревоги: **{THRESHOLD}**
- Нормальный диапазон: **{normal_low:.2f} ... {normal_high:.2f}**
- Шаг ряда: **{step_seconds}** секунд
- Тестовых наблюдений: **{len(test_y)}**
- Аномалий в тесте: **{int(test_y.sum())}**

## Матрица ошибок

|  | прогноз: норма | прогноз: аномалия |
|---|---:|---:|
| правда: норма | {matrix[0, 0]} | {matrix[0, 1]} |
| правда: аномалия | {matrix[1, 0]} | {matrix[1, 1]} |

## Метрики

| Метрика | Значение |
|---|---:|
| Accuracy | {accuracy:.4f} |
| Precision | {precision:.4f} |
| Recall | {recall:.4f} |
| F1 | {f1:.4f} |

## Действия дежурного на тестовой выборке

| Действие | Сколько точек |
|---|---:|
| НАБЛЮДАТЬ | {action_counts.get('НАБЛЮДАТЬ', 0)} |
| ПРОВЕРИТЬ | {action_counts.get('ПРОВЕРИТЬ', 0)} |
| РЕАГИРОВАТЬ | {action_counts.get('РЕАГИРОВАТЬ', 0)} |

## Простыми словами

- **Recall** показывает, какую долю настоящих аномалий мы поймали.
- **Precision** показывает, какая доля тревог оказалась правдой.
- Тревога теперь ставится только при выходе значения из нормального
  диапазона. Поэтому система больше не реагирует на обычную температуру,
  хотя часть отклонений всё ещё может быть ложной.
- Полнота по точкам ниже, зато ложных срабатываний стало заметно меньше.
"""
    METRICS_PATH.write_text(report, encoding="utf-8")

    print(f"\nПрогнозы сохранены в {OUTPUT_PATH}")
    print(f"Метрики сохранены в {METRICS_PATH}")


if __name__ == "__main__":
    main()
