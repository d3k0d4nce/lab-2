
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Загружаем исходный CSV
file_path = "data/ambient_temperature_system_failure.csv"

df = pd.read_csv(file_path)

print("Первые пять строк:")
print(df.head())

print("\nРазмер данных:")
print(df.shape)

# 2. Проверяем названия столбцов
print("\nНазвания столбцов:")
print(df.columns.tolist())

# 3. Преобразуем timestamp в дату
df["timestamp"] = pd.to_datetime(df["timestamp"])

# 4. Проверяем пропуски
print("\nПропущенные значения:")
print(df.isnull().sum())

# 5. Проверяем дубликаты
print("\nКоличество дубликатов:")
print(df.duplicated().sum())

print("\nКоличество повторяющихся временных меток:")
print(df["timestamp"].duplicated().sum())

# 6. Проверяем временной интервал
df = df.sort_values("timestamp")

intervals = df["timestamp"].diff()

print("\nЧастота измерений:")
print(intervals.value_counts())

print("\nМедианный интервал:")
print(intervals.median())

# 7. Статистика температуры
print("\nСтатистика:")
print(df["value"].describe())

# Проверяем временные разрывы
expected_interval = pd.Timedelta(hours=1)

gaps = intervals[intervals > expected_interval]

print("\nКоличество временных разрывов:")
print(len(gaps))

print("\nВременные разрывы:")
print(gaps)

# 8. График временного ряда
plt.figure(figsize=(14, 5))

plt.plot(
    df["timestamp"],
    df["value"],
    linewidth=0.7
)

plt.title("Температура во времени")
plt.xlabel("Время")
plt.ylabel("Температура")

plt.grid(True)
plt.tight_layout()

plt.savefig("results/temperature.png")
plt.show()

