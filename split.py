
import pandas as pd

# 1. Загружаем данные с метками аномалий
df = pd.read_csv("results/labeled_data.csv")

# 2. Преобразуем время и сортируем записи
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# 3. Определяем границу разделения: 70% / 30%
split_index = int(len(df) * 0.7)

train = df.iloc[:split_index].copy()
test = df.iloc[split_index:].copy()

# 4. Выводим размеры выборок
print("Обучающая выборка:")
print("Количество записей:", len(train))
print("Начало:", train["timestamp"].min())
print("Конец:", train["timestamp"].max())

print("\nТестовая выборка:")
print("Количество записей:", len(test))
print("Начало:", test["timestamp"].min())
print("Конец:", test["timestamp"].max())

# 5. Считаем нормальные и аномальные точки
print("\nАномалии в обучающей выборке:")
print(train["is_anomaly"].value_counts())

print("\nАномалии в тестовой выборке:")
print(test["is_anomaly"].value_counts())

# 6. Сохраняем выборки
train.to_csv("results/train.csv", index=False)
test.to_csv("results/test.csv", index=False)

print("\nРазделение успешно завершено!")
