
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# 1. Загружаем обучающую и тестовую выборки
train = pd.read_csv("results/train.csv")
test = pd.read_csv("results/test.csv")

# 2. Оставляем только нормальные точки обучения
normal_train = train[train["is_anomaly"] == 0]

# 3. Рассчитываем статистические характеристики
mean_value = normal_train["value"].mean()
std_value = normal_train["value"].std()

# 4. Устанавливаем пороговые границы
lower_threshold = mean_value - 3 * std_value
upper_threshold = mean_value + 3 * std_value

print("Среднее значение:", mean_value)
print("Стандартное отклонение:", std_value)
print("Нижний порог:", lower_threshold)
print("Верхний порог:", upper_threshold)

# 5. Проверяем тестовые данные
test["prediction"] = (
    (test["value"] < lower_threshold) |
    (test["value"] > upper_threshold)
).astype(int)

# 6. Сравниваем прогноз с настоящей разметкой
y_true = test["is_anomaly"]
y_pred = test["prediction"]

print("\nМатрица ошибок:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nОтчёт о качестве:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Норма", "Аномалия"],
    zero_division=0
))

# 7. Сохраняем результаты
test.to_csv("results/test_predictions.csv", index=False)

print("\nОценка базового алгоритма завершена!")
