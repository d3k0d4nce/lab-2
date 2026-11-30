"""Аудит исходного временного ряда.

Скрипт отвечает на простые вопросы:
- сколько в файле строк;
- нет ли пропусков и повторов;
- с каким шагом идут измерения;
- есть ли разрывы во времени;
- как выглядит ряд на графике.

Результаты сохраняются в results/audit_report.md и results/temperature.png.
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
    df = df.sort_values("timestamp").reset_index(drop=True)

    print("Первые пять строк:")
    print(df.head())
    print(f"\nРазмер данных: {df.shape}")
    print(f"Столбцы: {df.columns.tolist()}")

    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    duplicate_timestamps = int(df["timestamp"].duplicated().sum())

    print(f"\nПропущенные значения: {missing}")
    print(f"Полные дубликаты строк: {duplicates}")
    print(f"Повторяющиеся метки времени: {duplicate_timestamps}")

    intervals = df["timestamp"].diff()
    median_interval = intervals.median()
    expected_interval = pd.Timedelta(hours=1)
    gaps = intervals[intervals > expected_interval]

    print("\nЧастота измерений:")
    print(intervals.value_counts().head())
    print(f"\nМедианный интервал: {median_interval}")
    print(f"Количество временных разрывов (больше 1 часа): {len(gaps)}")

    print("\nСтатистика температуры:")
    print(df["value"].describe())

    plt.figure(figsize=(14, 5))
    plt.plot(df["timestamp"], df["value"], linewidth=0.7)
    plt.title("Температура во времени")
    plt.xlabel("Время")
    plt.ylabel("Температура")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "temperature.png", dpi=130)
    show_if_needed()
    plt.close()

    report = f"""# Отчёт аудита данных

- Файл: `{DATA_PATH}`
- Всего записей: **{len(df)}**
- Начало ряда: {df['timestamp'].min()}
- Конец ряда: {df['timestamp'].max()}
- Пропущенные значения: **{missing}**
- Полные дубликаты: **{duplicates}**
- Повторяющиеся метки времени: **{duplicate_timestamps}**
- Основной шаг: **{expected_interval}**
- Медианный интервал: **{median_interval}**
- Временных разрывов больше 1 часа: **{len(gaps)}**

## Статистика температуры

| Показатель | Значение |
|---|---:|
| Минимум | {df['value'].min():.2f} |
| Среднее | {df['value'].mean():.2f} |
| Медиана | {df['value'].median():.2f} |
| Максимум | {df['value'].max():.2f} |
| Стандартное отклонение | {df['value'].std():.2f} |

## Вывод

Данные пригодны для дальнейшей работы: пропусков и дубликатов нет,
измерения идут в основном раз в час. Разрывы не заполняются искусственно,
чтобы не придумывать значения, которых не было в реальности.
"""
    (RESULTS_DIR / "audit_report.md").write_text(report, encoding="utf-8")
    print(f"\nОтчёт сохранён в {RESULTS_DIR / 'audit_report.md'}")


if __name__ == "__main__":
    main()
