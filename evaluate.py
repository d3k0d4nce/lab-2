
import pandas as pd
import matplotlib.pyplot as plt

# 1. Загружаем тестовые данные с прогнозами
df = pd.read_csv("results/test_predictions.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

# 2. Разделяем точки на четыре группы
true_positive = df[
    (df["is_anomaly"] == 1) &
    (df["prediction"] == 1)
]

false_negative = df[
    (df["is_anomaly"] == 1) &
    (df["prediction"] == 0)
]

false_positive = df[
    (df["is_anomaly"] == 0) &
    (df["prediction"] == 1)
]

# 3. Строим график температуры
plt.figure(figsize=(15, 7))

plt.plot(
    df["timestamp"],
    df["value"],
    color="steelblue",
    linewidth=0.7,
    label="Температура"
)

# 4. Правильно обнаруженные аномалии
plt.scatter(
    true_positive["timestamp"],
    true_positive["value"],
    color="green",
    s=15,
    label="Обнаруженные аномалии (TP)"
)

# 5. Пропущенные аномалии
plt.scatter(
    false_negative["timestamp"],
    false_negative["value"],
    color="red",
    s=15,
    label="Пропущенные аномалии (FN)"
)

# 6. Ложные тревоги
plt.scatter(
    false_positive["timestamp"],
    false_positive["value"],
    color="orange",
    s=15,
    label="Ложные тревоги (FP)"
)

plt.title("Результаты обнаружения аномалий: тестовая выборка")
plt.xlabel("Время")
plt.ylabel("Температура")
plt.legend()
plt.grid(True)
plt.tight_layout()

# 7. Сохраняем график
plt.savefig("results/baseline_evaluation.png")

plt.show()

# 8. Выводим количество точек в каждой группе
print("Правильно обнаруженные аномалии (TP):", len(true_positive))
print("Пропущенные аномалии (FN):", len(false_negative))
print("Ложные тревоги (FP):", len(false_positive))

print("\nГрафик сохранён в results/baseline_evaluation.png")
