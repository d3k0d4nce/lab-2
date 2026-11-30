"""Разметка ряда по известным окнам аномалий из NAB.

Берём готовые интервалы из data/combined_windows.json. Всё, что попало
в эти интервалы, помечаем как аномалию (is_anomaly = 1), остальное — норма.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plotting import show_if_needed

DATA_PATH = Path("data/ambient_temperature_system_failure.csv")
WINDOWS_PATH = Path("data/combined_windows.json")
SERIES_NAME = "realKnownCause/ambient_temperature_system_failure.csv"
RESULTS_DIR = Path("results")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    with WINDOWS_PATH.open("r", encoding="utf-8") as file:
        labels = json.load(file)

    windows = labels[SERIES_NAME]
    print("Интервалы аномалий из NAB:")
    for start, end in windows:
        print(f"- {start} ... {end}")

    df["is_anomaly"] = 0
    for start, end in windows:
        mask = df["timestamp"].between(pd.Timestamp(start), pd.Timestamp(end))
        df.loc[mask, "is_anomaly"] = 1

    normal_count = int((df["is_anomaly"] == 0).sum())
    anomaly_count = int((df["is_anomaly"] == 1).sum())

    print(f"\nНормальных наблюдений: {normal_count}")
    print(f"Аномальных наблюдений: {anomaly_count}")

    anomalies = df[df["is_anomaly"] == 1]
    plt.figure(figsize=(15, 6))
    plt.plot(df["timestamp"], df["value"], linewidth=0.7, label="Температура")
    plt.scatter(
        anomalies["timestamp"],
        anomalies["value"],
        color="red",
        s=8,
        label="Аномалии по разметке NAB",
    )
    plt.title("Температура и размеченные аномалии")
    plt.xlabel("Время")
    plt.ylabel("Температура")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "temperature_labels.png", dpi=130)
    show_if_needed()
    plt.close()

    df.to_csv(RESULTS_DIR / "labeled_data.csv", index=False)
    print(f"\nРазмеченные данные сохранены в {RESULTS_DIR / 'labeled_data.csv'}")


if __name__ == "__main__":
    main()
