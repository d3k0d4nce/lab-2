"""Простая проверка суточной сезонности.

Считаем среднюю температуру для каждого часа суток. Если график похож
на волну, значит у ряда есть суточный ритм, и детектор должен сравнивать
значение с этим же часом, а не просто со средним по всему ряду.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plotting import show_if_needed

DATA_PATH = Path("data/ambient_temperature_system_failure.csv")
RESULTS_DIR = Path("results")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour

    hourly_mean = df.groupby("hour")["value"].mean()
    amplitude = hourly_mean.max() - hourly_mean.min()

    print("Средняя температура по часам суток:")
    for hour, value in hourly_mean.items():
        print(f"{hour:02d}:00  {value:.2f}")

    print(f"\nРазмах средних по часам: {amplitude:.2f}")
    print(f"Среднее по ряду: {df['value'].mean():.2f}")
    print(f"Стандартное отклонение ряда: {df['value'].std():.2f}")

    plt.figure(figsize=(10, 5))
    plt.plot(hourly_mean.index, hourly_mean.values, marker="o")
    plt.title("Средняя температура по часам суток")
    plt.xlabel("Час суток")
    plt.ylabel("Средняя температура")
    plt.xticks(range(24))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "seasonality.png", dpi=130)
    show_if_needed()
    plt.close()

    report = f"""# Проверка сезонности

- Размах средних значений по часам суток: **{amplitude:.2f}**
- Среднее по ряду: **{df['value'].mean():.2f}**
- Стандартное отклонение: **{df['value'].std():.2f}**

## Вывод

Суточный ход температуры виден на графике `results/seasonality.png`.
Поэтому в детекторе используется сезонный признак: текущее значение
сравнивается с типичным значением в этот же час за предыдущие дни.
"""
    (RESULTS_DIR / "seasonality_report.md").write_text(report, encoding="utf-8")
    print(f"\nГрафик и отчёт сохранены в {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
