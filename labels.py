
import pandas as pd
import json
import matplotlib.pyplot as plt

# 1. Загружаем исходные данные
df = pd.read_csv(
    "data/ambient_temperature_system_failure.csv"
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)

# 2. Загружаем разметку NAB
with open(
    "data/combined_windows.json",
    "r",
    encoding="utf-8"
) as file:
    labels = json.load(file)

# 3. Выбираем разметку нашего временного ряда
series_name = (
    "realKnownCause/"
    "ambient_temperature_system_failure.csv"
)

anomaly_windows = labels[series_name]

print("Найденные интервалы аномалий:")
print(anomaly_windows)

# 4. Создаём столбец с метками
df["is_anomaly"] = 0

# 5. Отмечаем аномальные интервалы
for start, end in anomaly_windows:

    start = pd.to_datetime(start)
    end = pd.to_datetime(end)

    mask = (
        (df["timestamp"] >= start) &
        (df["timestamp"] <= end)
    )

    df.loc[mask, "is_anomaly"] = 1

# 6. Считаем количество нормальных и аномальных точек
normal_count = (df["is_anomaly"] == 0).sum()

anomaly_count = (df["is_anomaly"] == 1).sum()

print("\nКоличество нормальных точек:")
print(normal_count)

print("\nКоличество аномальных точек:")
print(anomaly_count)

# 7. Строим график
plt.figure(figsize=(15, 6))

plt.plot(
    df["timestamp"],
    df["value"],
    label="Температура",
    linewidth=0.7
)

anomalies = df[df["is_anomaly"] == 1]

plt.scatter(
    anomalies["timestamp"],
    anomalies["value"],
    color="red",
    s=8,
    label="Размеченные аномалии"
)

plt.title("Температура и размеченные аномалии NAB")
plt.xlabel("Время")
plt.ylabel("Температура")

plt.legend()
plt.grid(True)
plt.tight_layout()

# 8. Сохраняем график и размеченные данные
plt.savefig("results/temperature_labels.png")

df.to_csv(
    "results/labeled_data.csv",
    index=False
)

plt.show()

print("\nРазметка успешно завершена!")
