"""Хронологическое разделение данных на обучение и проверку.

Важно: перемешивать строки нельзя. Модель должна учиться на прошлом
и проверяться на будущем, иначе оценка будет нечестной.
"""

from pathlib import Path

import pandas as pd

LABELED_PATH = Path("results/labeled_data.csv")
RESULTS_DIR = Path("results")


def main():
    df = pd.read_csv(LABELED_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    split_index = int(len(df) * 0.70)
    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    print("Обучающая выборка (70%):")
    print(f"  записей: {len(train)}")
    print(f"  период: {train['timestamp'].min()} ... {train['timestamp'].max()}")
    print(f"  аномалий: {int(train['is_anomaly'].sum())}")

    print("\nТестовая выборка (30%):")
    print(f"  записей: {len(test)}")
    print(f"  период: {test['timestamp'].min()} ... {test['timestamp'].max()}")
    print(f"  аномалий: {int(test['is_anomaly'].sum())}")

    train.to_csv(RESULTS_DIR / "train.csv", index=False)
    test.to_csv(RESULTS_DIR / "test.csv", index=False)
    print(f"\nФайлы сохранены в {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
