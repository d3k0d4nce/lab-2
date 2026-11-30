"""Наглядная оценка: где система выдала событие, а где был реальный сбой.

Мы больше не рисуем каждую точку как ложную тревогу. На графике:

- красная полоса — размеченное окно аномалии из NAB;
- оранжевая полоса — подтверждённый эпизод, который нашла система;
- маркер на графике — момент оповещения дежурного;
- зелёный маркер — восстановление, эпизод закрыт.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plotting import show_if_needed

PREDICTIONS_PATH = Path("results/test_predictions.csv")
RESULTS_DIR = Path("results")


def _label_windows(df):
    windows = []
    in_window = False
    for _, row in df.iterrows():
        if row["is_anomaly"] == 1 and not in_window:
            start = row["timestamp"]
            in_window = True
        if in_window and (row["is_anomaly"] == 0):
            windows.append((start, previous_timestamp))
            in_window = False
        previous_timestamp = row["timestamp"]
    if in_window:
        windows.append((start, previous_timestamp))
    return windows


def main():
    df = pd.read_csv(PREDICTIONS_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    true_positive = df[(df["is_anomaly"] == 1) & (df["prediction"] == 1)]
    false_negative = df[(df["is_anomaly"] == 1) & (df["prediction"] == 0)]
    false_positive = df[(df["is_anomaly"] == 0) & (df["prediction"] == 1)]

    episodes = df[df["episode_id"] != -1]
    starts = df[df["episode_start"] == 1]
    ends = df[df["episode_end"] == 1]

    print(f"Точек в подтверждённых эпизодах (TP): {len(true_positive)}")
    print(f"Пропущено точек (FN): {len(false_negative)}")
    print(f"Ложных точек (FP): {len(false_positive)}")
    print(f"Эпизодов: {episodes['episode_id'].nunique()}")

    intervals = df["timestamp"].diff().dt.total_seconds()
    step = intervals[intervals > 0].median()
    no_big_gap = intervals.isna() | (intervals <= 1.5 * step)
    plot_values = df["value"].where(no_big_gap)

    fig, ax = plt.subplots(figsize=(15, 7))
    ax.plot(
        df["timestamp"],
        plot_values,
        color="steelblue",
        linewidth=0.8,
        label="Температура",
    )

    for start, end in _label_windows(df):
        ax.axvspan(start, end, color="red", alpha=0.12, label="Окно аномалии NAB")

    for episode_id, group in episodes.groupby("episode_id"):
        ax.axvspan(
            group["timestamp"].min(),
            group["timestamp"].max(),
            color="orange",
            alpha=0.35,
            label="Найденный эпизод",
        )

    warnings = starts[starts["alert_type"] == "WARNING"]
    incidents = starts[starts["alert_type"] == "INCIDENT"]

    ax.scatter(
        warnings["timestamp"],
        warnings["value"],
        color="darkorange",
        marker="^",
        s=70,
        edgecolor="black",
        zorder=5,
        label="Оповещение: ПРОВЕРИТЬ",
    )
    ax.scatter(
        incidents["timestamp"],
        incidents["value"],
        color="red",
        marker="^",
        s=80,
        edgecolor="black",
        zorder=5,
        label="Оповещение: РЕАГИРОВАТЬ",
    )
    ax.scatter(
        ends["timestamp"],
        ends["value"],
        color="green",
        marker="o",
        s=55,
        edgecolor="black",
        zorder=5,
        label="Восстановление",
    )

    ax.set_title("Результат: модель + правила действий")
    ax.set_xlabel("Время")
    ax.set_ylabel("Температура")
    ax.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper right")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "baseline_evaluation.png", dpi=130)
    show_if_needed()
    plt.close(fig)

    print(f"График сохранён в {RESULTS_DIR / 'baseline_evaluation.png'}")


if __name__ == "__main__":
    main()
