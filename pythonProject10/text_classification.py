import numpy as np #python text_classification.py
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
import os

# Пример использования с несколькими файлами
file_paths = [
    'path_to_your_text_file.txt',
    'path_to_your_text_file2.txt',
    'path_to_your_text_file3.txt',
    'path_to_your_text_file4.txt',
    'path_to_your_text_file5.txt',
    'path_to_your_text_file6.txt',
    'path_to_your_text_file7.txt',
    'path_to_your_text_file8.txt',
    'path_to_your_text_file9.txt',
    'path_to_your_text_file10.txt',
    'path_to_your_text_file11.txt',
    'path_to_your_text_file12.txt'
]

# Проверка наличия файлов
for file_path in file_paths:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Файл не найден: {file_path}")


def process_text(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()
    return text


processed_texts = [process_text(file_path) for file_path in file_paths]

# Векторизация текста с использованием TfidfVectorizer
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(processed_texts).toarray()

# Создание меток для файлов
y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

# Проверка данных перед обучением модели
print("Data shape:", X.shape)
print("Labels:", y)
print("Class distribution:", Counter(y))


# Балансировка классов
def balance_classes(X, y):
    class_counts = Counter(y)
    max_count = max(class_counts.values())

    X_balanced = []
    y_balanced = []

    for class_label, count in class_counts.items():
        class_indices = np.where(y == class_label)[0]
        class_samples = X[class_indices]

        if count < max_count:
            resampled_indices = np.random.choice(class_indices, size=max_count, replace=True)
            X_resampled = X[resampled_indices]
            y_resampled = np.array([class_label] * max_count)
        else:
            X_resampled = class_samples
            y_resampled = np.array([class_label] * count)

        X_balanced.append(X_resampled)
        y_balanced.append(y_resampled)

    return np.vstack(X_balanced), np.hstack(y_balanced)

X_balanced, y_balanced = balance_classes(X, y)

print("Balanced Data shape:", X_balanced.shape)
print("Balanced Labels distribution:", Counter(y_balanced))

# Разделение данных на обучающую и тестовую выборки для финальной оценки
X_train, X_test, y_train, y_test = train_test_split(X_balanced, y_balanced, test_size=0.5, random_state=42)

# Настройка гиперпараметров для Gradient Boosting с использованием Grid Search с 3-fold кросс-валидацией
param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7]
}

grid = GridSearchCV(GradientBoostingClassifier(), param_grid, refit=True, verbose=2, cv=3)
grid.fit(X_train, y_train)

# Лучшие параметры
print("Best parameters found by Grid Search:", grid.best_params_)

# Оценка модели на тестовых данных
y_pred = grid.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Test Classification Report:")
print(classification_report(y_test, y_pred))
print("Test Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
