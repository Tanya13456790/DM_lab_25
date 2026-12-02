
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

from catboost import CatBoostClassifier
from xgboost import XGBClassifier


# Загрузка датасета
data = pd.read_csv("car_evaluation.csv", sep=None, engine="python", header=None)

data.columns = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety", "class"
]

print("Размер датасета:", data.shape)
print("\nРаспределение классов:")
print(data["class"].value_counts())


# Разделение признаков и целевой переменной
X = data.drop("class", axis=1)
y = data["class"]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)


# Кодирование категориальных признаков
encoder = OneHotEncoder(handle_unknown="ignore")
X_encoded = encoder.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nОбучающая выборка:", X_train.shape)
print("Тестовая выборка:", X_test.shape)


# Создание моделей
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "AdaBoost": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=100,
        random_state=42
    ),

    "CatBoost": CatBoostClassifier(
        iterations=100,
        depth=6,
        learning_rate=0.1,
        verbose=False,
        random_seed=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=42
    )
}


# Обучение и оценка моделей
results = {}
feature_importances = {}

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Модель:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    predictions = np.asarray(predictions).reshape(-1).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    results[name] = accuracy

    print("Accuracy:", round(accuracy, 4))

    # Получение важности признаков
    importances = model.feature_importances_

    # Объединение категорий в исходные признаки
    grouped_importances = {}
    start = 0

    for feature, categories in zip(X.columns, encoder.categories_):

        end = start + len(categories)

        grouped_importances[feature] = np.sum(importances[start:end])

        start = end

    feature_importances[name] = grouped_importances


# Сравнение моделей
print("\n" + "=" * 50)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 50)

for name, accuracy in sorted(
    results.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{name}: {accuracy:.4f}")

best_model = max(results, key=results.get)
print("\nЛучшая модель:", best_model)


# Вывод важности признаков для каждой модели
print("\n" + "=" * 50)
print("ВАЖНОСТЬ ПРИЗНАКОВ")
print("=" * 50)

importance_table = pd.DataFrame(feature_importances).T

for name, values in feature_importances.items():

    print("\nМодель:", name)

    for feature, importance in sorted(
        values.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"{feature}: {importance:.4f}")


# График сравнения моделей
plt.figure(figsize=(9, 5))

plt.bar(results.keys(), results.values())

plt.title("Сравнение моделей")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("comparison.png")
plt.show()


# Отдельные графики важности признаков
for name, values in feature_importances.items():

    sorted_values = sorted(
        values.items(),
        key=lambda x: x[1],
        reverse=True
    )

    features = [item[0] for item in sorted_values]
    importances = [item[1] for item in sorted_values]

    plt.figure(figsize=(8, 5))

    plt.bar(features, importances)

    plt.title("Важность признаков: " + name)
    plt.xlabel("Признаки")
    plt.ylabel("Feature Importance")

    plt.xticks(rotation=0)
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig("importance_" + filename + ".png")
    plt.show()


print("\nЛабораторная работа №5 завершена.")
