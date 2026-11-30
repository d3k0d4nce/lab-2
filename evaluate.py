"""Наглядная оценка: где детектор попал, где пропустил, где ошибся.

Зелёные точки — правильно найденные аномалии (TP).
Красные — пропущенные аномалии (FN).
Оранжевые — ложные тревоги (FP).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plotting import show_if_needed

PREDICTIONS_PATH = Path("results/test_predictions.csv")
RESULTS_DIR = Path("results")


def main():
    df = pd.read_csv(PREDICTIONS_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    true_positive = df[(df["is_anomaly"] == 1) & (df["prediction"] == 1)]
    false_negative = df[(df["is_anomaly"] == 1) & (df["prediction"] == 0)]
    false_positive = df[(df["is_anomaly"] == 0) & (df["prediction"] == 1)]

    print(f"Правильно найдено аномалий (TP): {len(true_positive)}")
    print(f"Пропущено аномалий (FN): {len(false_negative)}")
    print(f"Ложных тревог (FP): {len(false_positive)}")

    intervals = df["timestamp"].diff().dt.total_seconds()
    step = intervals[intervals > 0].median()
    no_big_gap = intervals.isna() | (intervals <= 1.5 * step)
    plot_values = df["value"].where(no_big_gap)

    plt.figure(figsize=(15, 7))
    plt.plot(
        df["timestamp"],
        plot_values,
        color="steelblue",
        linewidth=0.7,
        label="Температура",
    )
    plt.scatter(
        true_positive["timestamp"],
        true_positive["value"],
        color="green",
        s=15,
        label="Найдено верно (TP)",
    )
    plt.scatter(
        false_negative["timestamp"],
        false_negative["value"],
        color="red",
        s=15,
        label="Пропущено (FN)",
    )
    plt.scatter(
        false_positive["timestamp"],
        false_positive["value"],
        color="orange",
        s=15,
        label="Ложная тревога (FP)",
    )
    plt.title("Результаты базового детектора на тестовой выборке")
    plt.xlabel("Время")
    plt.ylabel("Температура")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "baseline_evaluation.png", dpi=130)
    show_if_needed()
    plt.close()

    print(f"\nГрафик сохранён в {RESULTS_DIR / 'baseline_evaluation.png'}")


if __name__ == "__main__":
    main()
