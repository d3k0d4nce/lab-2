"""Базовый пороговый детектор аномалий.

Идея простая и не требует обучения сложной модели:

1. Для каждой точки смотрим, насколько она отличается от типичного
   значения в этот же час в предыдущие 7 дней (сезонный признак).
2. Отдельно смотрим, насколько текущий уровень отличается от обычного
   уровня ряда (признак уровня).
3. Берём худшее из двух отклонений и сглаживаем его за 14 дней. Так
   детектор ловит не одиночный выброс, а устойчивый сдвиг температуры.
4. Порог не задаём числом. Для каждой точки берём 85-й и 95-й процентили
   score за прошлые 56 дней. Поэтому порог подстраивается под текущий
   режим ряда и не требует проверять сырые значения по диапазону.

По тестовой выборке пороги не подбираются: в каждый момент времени
используются только прошлые значения score.

Действия дежурного:
  score < warning     -> НАБЛЮДАТЬ
  warning<=score<inc  -> ПРОВЕРИТЬ
  score >= incident   -> РЕАГИРОВАТЬ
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

SMOOTH_DAYS = 14
THRESHOLD_WINDOW_DAYS = 56
WARNING_QUANTILE = 0.85
INCIDENT_QUANTILE = 0.95
VALIDATION_FRACTION = 0.7


def adaptive_threshold(score, window, quantile):
    """Порог по прошлым значениям score, без заглядывания вперёд."""
    min_periods = max(24, window // 8)
    rolling = (
        score.rolling(window=window, min_periods=min_periods)
        .quantile(quantile)
        .shift(1)
    )
    expanding = (
        score.expanding(min_periods=1)
        .quantile(quantile)
        .shift(1)
    )
    return rolling.fillna(expanding).fillna(score.iloc[0]).to_numpy()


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

    raw_score = pd.Series(
        np.maximum(
            features["z_seas"].abs().to_numpy(),
            features["z_level"].abs().to_numpy(),
        ),
        index=full.index,
    )
    smooth_points = max(1, SMOOTH_DAYS * context.period)
    score_series = (
        raw_score.rolling(
            window=smooth_points,
            min_periods=max(1, smooth_points // 4),
        )
        .mean()
        .fillna(0.0)
    )
    score = score_series.to_numpy()

    threshold_window = max(1, THRESHOLD_WINDOW_DAYS * context.period)
    warning_threshold = adaptive_threshold(
        score_series, threshold_window, WARNING_QUANTILE
    )
    incident_threshold = adaptive_threshold(
        score_series, threshold_window, INCIDENT_QUANTILE
    )
    incident_threshold = np.maximum(incident_threshold, warning_threshold)

    validation_start = int(train_len * VALIDATION_FRACTION)
    validation_y = labels[validation_start:train_len]
    validation_score = score[validation_start:train_len]
    validation_threshold = warning_threshold[validation_start:train_len]
    validation_prediction = (validation_score >= validation_threshold).astype(int)

    validation_accuracy = accuracy_score(validation_y, validation_prediction)
    validation_precision = precision_score(
        validation_y, validation_prediction, zero_division=0
    )
    validation_recall = recall_score(
        validation_y, validation_prediction, zero_division=0
    )
    validation_f1 = f1_score(validation_y, validation_prediction, zero_division=0)

    test_score = score[train_len:]
    test_warning = warning_threshold[train_len:]
    test_incident = incident_threshold[train_len:]
    test_y = labels[train_len:]
    test_prediction = (test_score >= test_warning).astype(int)

    matrix = confusion_matrix(test_y, test_prediction, labels=[0, 1])

    print("БАЗОВЫЙ ДЕТЕКТОР: СГЛАЖЕННЫЙ СЕЗОННЫЙ Z-SCORE + УРОВЕНЬ")
    print(f"Сглаживание score: {SMOOTH_DAYS} дней")
    print(f"Окно адаптивных порогов: {THRESHOLD_WINDOW_DAYS} дней")
    print(
        f"Квантили порогов: {WARNING_QUANTILE:.0%} и "
        f"{INCIDENT_QUANTILE:.0%}"
    )
    print(
        "Порог предупреждения на тесте: "
        f"{test_warning.min():.3f} .. {test_warning.max():.3f}"
    )
    print(
        "Порог инцидента на тесте: "
        f"{test_incident.min():.3f} .. {test_incident.max():.3f}"
    )
    print(f"Шаг ряда: {step_seconds} секунд")
    print(f"Точек до первой аномалии (настройка масштаба): {first_anomaly}")

    print("\nКонтроль на validation:")
    print(f"Accuracy:  {validation_accuracy:.4f}")
    print(f"Precision: {validation_precision:.4f}")
    print(f"Recall:    {validation_recall:.4f}")
    print(f"F1:        {validation_f1:.4f}")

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
    output["warning_threshold"] = test_warning
    output["incident_threshold"] = test_incident
    output["prediction"] = test_prediction

    output["action"] = np.select(
        [
            test_score < test_warning,
            test_score < test_incident,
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

## Настройка

- Сглаживание score: **{SMOOTH_DAYS} дней**
- Окно адаптивных порогов: **{THRESHOLD_WINDOW_DAYS} дней**
- Квантили: **{WARNING_QUANTILE:.0%}** для предупреждения,
  **{INCIDENT_QUANTILE:.0%}** для инцидента
- Порог предупреждения на тесте: **{test_warning.min():.3f} – {test_warning.max():.3f}**
- Порог инцидента на тесте: **{test_incident.min():.3f} – {test_incident.max():.3f}**
- Шаг ряда: **{step_seconds}** секунд
- Тестовых наблюдений: **{len(test_y)}**
- Аномалий в тесте: **{int(test_y.sum())}**

## Контроль на validation

| Метрика | Значение |
|---|---:|
| Accuracy | {validation_accuracy:.4f} |
| Precision | {validation_precision:.4f} |
| Recall | {validation_recall:.4f} |
| F1 | {validation_f1:.4f} |

## Матрица ошибок на тесте

|  | прогноз: норма | прогноз: аномалия |
|---|---:|---:|
| правда: норма | {matrix[0, 0]} | {matrix[0, 1]} |
| правда: аномалия | {matrix[1, 0]} | {matrix[1, 1]} |

## Метрики на тесте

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
- Score сглаживается за 14 дней, поэтому детектор реагирует на устойчивый
  сдвиг температуры, а не на одну случайную точку.
- Порог плавает: для каждой точки он считается по прошлым 56 дням.
  Поэтому он подстраивается под текущий режим ряда и не задаётся руками.
- По тестовой выборке пороги не подбираются: используются только прошлые
  значения score.
"""
    METRICS_PATH.write_text(report, encoding="utf-8")

    print(f"\nПрогнозы сохранены в {OUTPUT_PATH}")
    print(f"Метрики сохранены в {METRICS_PATH}")


if __name__ == "__main__":
    main()
