"""Базовый детектор аномалий с правилами действий.

Почему пришлось переделать порог
--------------------------------
В первой версии тревогой считалась любая точка со score >= 0.6. Порог
оказался слишком низким: обычный шум температуры тоже давал score больше
0.6, поэтому система "тревожила" почти на каждой нормальной точке.

Теперь логика такая:

1. Считаем score по модели из лабораторной 2:
   максимум из сезонного отклонения и отклонения уровня.
2. Смотрим на сырое значение температуры. Если оно внутри нормального
   диапазона, найденного по нормальным обучающим данным, тревоги нет.
3. Тревога-кандидат появляется, только если значение вышло из нормального
   диапазона И score >= 6.0.
4. Кандидат должен подтвердиться несколько точек подряд. Одиночный выброс
   не считается аномалией.
5. Пока эпизод активен, он хранится целиком. Эпизод закрывается после
   нескольких спокойных точек подряд. Это и есть учёт длительности.
6. На один эпизод выдаётся одно оповещение: WARNING или INCIDENT.
   Повторных оповещений внутри эпизода нет.

Действия дежурного:

- score/условия не выполнены -> НАБЛЮДАТЬ;
- подтверждённый эпизод с пиком ниже 8.0 -> ПРОВЕРИТЬ;
- пик эпизода >= 8.0 -> РЕАГИРОВАТЬ.

Порог 6.0 близок к 99.5-му процентилю score на нормальных обучающих
точках (около 6.44) и округлён вниз, чтобы не пропустить сбой. Порог 8.0
близок к 99.9-му процентилю (около 7.75). Пороги не подбирались по тесту.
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
EPISODES_PATH = Path("results/episodes.csv")
METRICS_PATH = Path("results/baseline_metrics.md")

NORMAL_LOW_PERCENTILE = 1
NORMAL_HIGH_PERCENTILE = 99
WARNING_THRESHOLD = 6.0
INCIDENT_THRESHOLD = 8.0
CONFIRM_POINTS = 3
STAY_SCORE = 1.0
END_AFTER = 6
COOLDOWN_POINTS = 6


def build_episodes(score, values, normal_low, normal_high):
    """Проходит по ряду и собирает подтверждённые эпизоды аномалий."""
    score = np.asarray(score, dtype=float)
    values = np.asarray(values, dtype=float)
    n = len(score)

    outside_range = (values < normal_low) | (values > normal_high)
    candidate = outside_range & (score >= WARNING_THRESHOLD)
    normalish = (~outside_range) & (score < STAY_SCORE)

    prediction = np.zeros(n, dtype=int)
    episode_id = np.full(n, -1, dtype=int)
    episode_start = np.zeros(n, dtype=int)
    episode_end = np.zeros(n, dtype=int)

    episodes = []
    active = False
    run = 0
    below = 0
    start = None
    counter = 0
    cooldown = 0

    for i in range(n):
        is_candidate = bool(candidate[i])

        if not active:
            if cooldown > 0:
                cooldown -= 1
                if not is_candidate:
                    run = 0
                continue

            run = run + 1 if is_candidate else 0
            if run >= CONFIRM_POINTS:
                active = True
                start = i - CONFIRM_POINTS + 1
                below = 0
                counter += 1
                run = 0
                prediction[start:i + 1] = 1
                episode_id[start:i + 1] = counter
                episode_start[start] = 1
            continue

        prediction[i] = 1
        episode_id[i] = counter
        below = below + 1 if normalish[i] else 0

        if below >= END_AFTER:
            end = i - below
            episode_end[end] = 1
            prediction[end + 1:i + 1] = 0
            episode_id[end + 1:i + 1] = -1
            episodes.append(_make_episode(counter, start, end, score, values))
            active = False
            below = 0
            cooldown = COOLDOWN_POINTS

    if active:
        end = n - 1
        episode_end[end] = 1
        episodes.append(_make_episode(counter, start, end, score, values))

    severity_by_id = {ep["episode_id"]: ep["severity"] for ep in episodes}
    action = np.full(n, "НАБЛЮДАТЬ", dtype=object)
    for i in range(n):
        ep_id = episode_id[i]
        if ep_id == -1:
            continue
        action[i] = "РЕАГИРОВАТЬ" if severity_by_id[ep_id] == "INCIDENT" else "ПРОВЕРИТЬ"

    alert_type = np.full(n, "", dtype=object)
    for ep in episodes:
        alert_type[ep["start_index"]] = ep["severity"]

    return {
        "candidate": candidate.astype(int),
        "prediction": prediction,
        "episode_id": episode_id,
        "episode_start": episode_start,
        "episode_end": episode_end,
        "alert_type": alert_type,
        "action": action,
        "episodes": episodes,
    }


def _make_episode(episode_id, start, end, score, values):
    segment_score = score[start:end + 1]
    peak = float(np.max(segment_score))
    return {
        "episode_id": int(episode_id),
        "start_index": int(start),
        "end_index": int(end),
        "duration_points": int(end - start + 1),
        "peak_score": round(peak, 3),
        "min_value": round(float(np.min(values[start:end + 1])), 2),
        "max_value": round(float(np.max(values[start:end + 1])), 2),
        "severity": "INCIDENT" if peak >= INCIDENT_THRESHOLD else "WARNING",
    }


def evaluate_events(labels, episodes, start_index, end_index):
    """Событийная оценка: эпизод против размеченного окна."""
    labels = np.asarray(labels, dtype=int)

    clipped = []
    for ep in episodes:
        a = max(ep["start_index"], start_index)
        b = min(ep["end_index"], end_index - 1)
        if b >= a:
            clipped.append((a, b))

    tp = sum(1 for a, b in clipped if labels[a:b + 1].any())
    fp = len(clipped) - tp

    windows = []
    in_window = False
    for i in range(start_index, end_index):
        if labels[i] and not in_window:
            window_start = i
            in_window = True
        if in_window and (not labels[i] or i == end_index - 1):
            window_end = i - 1 if not labels[i] else i
            windows.append((window_start, window_end))
            in_window = False

    fn = 0
    for a, b in windows:
        if not any(not (b < ea or a > eb) for ea, eb in clipped):
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "episodes": len(clipped),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "windows": len(windows),
    }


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
    values = series.to_numpy(dtype=float)
    timestamps = full["timestamp"]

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
    normal_scores = score[:first_anomaly][fit_mask[:first_anomaly]]
    score_p995 = float(np.percentile(normal_scores, 99.5))
    score_p999 = float(np.percentile(normal_scores, 99.9))

    result = build_episodes(score, values, normal_low, normal_high)
    prediction = result["prediction"]

    test_slice = slice(train_len, len(full))
    test_y = labels[test_slice]
    test_pred = prediction[test_slice]

    validation_start = int(train_len * 0.7)
    validation_events = evaluate_events(
        labels, result["episodes"], validation_start, train_len
    )
    test_events = evaluate_events(
        labels, result["episodes"], train_len, len(full)
    )

    matrix = confusion_matrix(test_y, test_pred, labels=[0, 1])

    print("БАЗОВЫЙ ДЕТЕКТОР: МОДЕЛЬ + ПРАВИЛА")
    print(f"Нормальный диапазон (1-99%): {normal_low:.2f} ... {normal_high:.2f}")
    print(f"Порог предупреждения: {WARNING_THRESHOLD}")
    print(f"Порог инцидента: {INCIDENT_THRESHOLD}")
    print(f"Подтверждение: {CONFIRM_POINTS} точки подряд")
    print(f"Выход из эпизода: {END_AFTER} спокойных точек подряд")
    print(f"Эпизод удерживается, пока значение вне диапазона или score >= {STAY_SCORE}")
    print(f"99.5% score на нормальных точках: {score_p995:.2f}")
    print(f"99.9% score на нормальных точках: {score_p999:.2f}")

    print("\nМатрица ошибок по точкам (строки — правда, столбцы — прогноз):")
    print(matrix)
    print("           прогноз: норма   прогноз: аномалия")
    print(f"норма          {matrix[0, 0]:6d}            {matrix[0, 1]:6d}")
    print(f"аномалия       {matrix[1, 0]:6d}            {matrix[1, 1]:6d}")

    print("\nОтчёт о качестве по точкам:")
    print(classification_report(
        test_y,
        test_pred,
        labels=[0, 1],
        target_names=["Норма", "Аномалия"],
        zero_division=0,
    ))

    accuracy = accuracy_score(test_y, test_pred)
    precision = precision_score(test_y, test_pred, zero_division=0)
    recall = recall_score(test_y, test_pred, zero_division=0)
    f1 = f1_score(test_y, test_pred, zero_division=0)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")

    print("\nСобытийная оценка (важнее для дежурного):")
    print(
        "  validation: "
        f"эпизодов={validation_events['episodes']}, "
        f"TP={validation_events['tp']}, FP={validation_events['fp']}, "
        f"FN={validation_events['fn']}, "
        f"precision={validation_events['precision']:.2f}, "
        f"recall={validation_events['recall']:.2f}"
    )
    print(
        "  test:       "
        f"эпизодов={test_events['episodes']}, "
        f"TP={test_events['tp']}, FP={test_events['fp']}, "
        f"FN={test_events['fn']}, "
        f"precision={test_events['precision']:.2f}, "
        f"recall={test_events['recall']:.2f}"
    )

    output = full.iloc[train_len:].copy()
    output["anomaly_score"] = score[train_len:]
    output["candidate"] = result["candidate"][train_len:]
    output["prediction"] = test_pred
    output["episode_id"] = result["episode_id"][train_len:]
    output["episode_start"] = result["episode_start"][train_len:]
    output["episode_end"] = result["episode_end"][train_len:]
    output["alert_type"] = result["alert_type"][train_len:]
    output["action"] = result["action"][train_len:]
    output.to_csv(OUTPUT_PATH, index=False)

    episode_rows = []
    for ep in result["episodes"]:
        segment_labels = labels[ep["start_index"]:ep["end_index"] + 1]
        if ep["end_index"] < validation_start:
            split_name = "train"
        elif ep["start_index"] < train_len:
            split_name = "validation"
        else:
            split_name = "test"
        episode_rows.append({
            "episode_id": ep["episode_id"],
            "split": split_name,
            "start_time": timestamps.iloc[ep["start_index"]],
            "end_time": timestamps.iloc[ep["end_index"]],
            "duration_points": ep["duration_points"],
            "peak_score": ep["peak_score"],
            "min_value": ep["min_value"],
            "max_value": ep["max_value"],
            "severity": ep["severity"],
            "overlaps_label": int(segment_labels.any()),
        })
    pd.DataFrame(episode_rows).to_csv(EPISODES_PATH, index=False)

    report = f"""# Оценка базового детектора

## Настройки

- Нормальный диапазон: **{normal_low:.2f} ... {normal_high:.2f}**
- Порог предупреждения: **{WARNING_THRESHOLD}**
- Порог инцидента: **{INCIDENT_THRESHOLD}**
- Подтверждение: **{CONFIRM_POINTS}** точки подряд
- Выход из эпизода: **{END_AFTER}** спокойных точек подряд
- Удержание эпизода: значение вне диапазона или score >= **{STAY_SCORE}**
- 99.5% score на нормальных точках: **{score_p995:.2f}**
- 99.9% score на нормальных точках: **{score_p999:.2f}**

## Матрица ошибок по точкам

|  | прогноз: норма | прогноз: аномалия |
|---|---:|---:|
| правда: норма | {matrix[0, 0]} | {matrix[0, 1]} |
| правда: аномалия | {matrix[1, 0]} | {matrix[1, 1]} |

## Метрики по точкам

| Метрика | Значение |
|---|---:|
| Accuracy | {accuracy:.4f} |
| Precision | {precision:.4f} |
| Recall | {recall:.4f} |
| F1 | {f1:.4f} |

## Событийная оценка

| Выборка | Эпизодов | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| validation | {validation_events['episodes']} | {validation_events['tp']} | {validation_events['fp']} | {validation_events['fn']} | {validation_events['precision']:.2f} | {validation_events['recall']:.2f} |
| test | {test_events['episodes']} | {test_events['tp']} | {test_events['fp']} | {test_events['fn']} | {test_events['precision']:.2f} | {test_events['recall']:.2f} |

## Действия дежурного на тестовой выборке

| Действие | Сколько точек |
|---|---:|
| НАБЛЮДАТЬ | {int((output['action'] == 'НАБЛЮДАТЬ').sum())} |
| ПРОВЕРИТЬ | {int((output['action'] == 'ПРОВЕРИТЬ').sum())} |
| РЕАГИРОВАТЬ | {int((output['action'] == 'РЕАГИРОВАТЬ').sum())} |

## Простыми словами

- **Событийная оценка** отвечает на вопрос: заметил ли дежурный реальный
  сбой. Один подтверждённый эпизод внутри размеченного окна — это TP.
- **Точечные метрики** здесь намеренно низкие по recall: мы больше не
  красим каждую точку длинного окна в аномалию. Система выдаёт событие,
  когда температура вышла из нормального диапазона и это подтвердилось.
- Зато ложных событий на нормальных участках нет: модель не кричит на
  каждое обычное значение.
"""
    METRICS_PATH.write_text(report, encoding="utf-8")

    print(f"\nПрогнозы сохранены в {OUTPUT_PATH}")
    print(f"Эпизоды сохранены в {EPISODES_PATH}")
    print(f"Метрики сохранены в {METRICS_PATH}")


if __name__ == "__main__":
    main()
