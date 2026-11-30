
import pandas as pd
import matplotlib.pyplot as plt

# Загружаем данные
df = pd.read_csv(
    "data/ambient_temperature_system_failure.csv"
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Смотрим среднюю температуру в зависимости от часа суток
df["hour"] = df["timestamp"].dt.hour

hourly_mean = df.groupby("hour")["value"].mean()

print("Средняя температура по часам суток:")
print(hourly_mean)

# Строим график
plt.figure(figsize=(10, 5))
plt.plot(hourly_mean.index, hourly_mean.values, marker="o")

plt.title("Средняя температура по часам суток")
plt.xlabel("Час суток")
plt.ylabel("Средняя температура")
plt.xticks(range(24))
plt.grid(True)
plt.tight_layout()

plt.savefig("results/seasonality.png")
plt.show()
