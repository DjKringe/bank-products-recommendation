# Рекомендации банковских продуктов

## Цель проекта

Цель проекта — построить MVP-систему, которая рекомендует клиентам банка подходящий банковский продукт на основе клиентских характеристик и истории уже подключённых продуктов.

В качестве baseline была построена модель бинарной классификации для продукта `ind_recibo_ult1`.

## Структура проекта

bank-products-recommendation/
- api/main.py — FastAPI-сервис для инференса модели.
- data/raw/ — исходный датасет.
- data/processed/ — подготовленные облегчённые данные.
- mlflow/run_mlflow.sh — скрипт запуска MLflow.
- models/bank_product_recommender.pkl — сохранённая модель.
- monitoring/monitoring.md — описание мониторинга.
- notebooks/bank_products_recommendation.ipynb — EDA и моделирование.
- src/prepare_data.py — подготовка данных.
- Dockerfile — сборка API-сервиса.
- requirements.txt — зависимости проекта.

## Данные

Исходный файл `train_ver2.csv` содержит ежемесячные записи о клиентах банка и их продуктах. Так как файл большой, он не должен храниться в GitHub.

Для подготовки данных используется команда:

python src/prepare_data.py

В результате создаются файлы:
- data/processed/recent_data.parquet
- data/processed/eda_sample.parquet
- data/processed/month_stats.csv
- data/processed/product_stats.csv

## Подход к моделированию

Задача сведена к бинарной классификации: предсказать наличие продукта `ind_recibo_ult1` у клиента в следующем месяце.

Используемые признаки:
- клиентские характеристики;
- география;
- активность клиента;
- доход;
- сегмент;
- текущий набор банковских продуктов.

Модель:
- RandomForestClassifier;
- предобработка через ColumnTransformer;
- категориальные признаки кодируются через OneHotEncoder;
- числовые признаки передаются в модель после заполнения пропусков.

## Метрики

Для оценки модели используются:
- ROC-AUC;
- PR-AUC;
- Precision@K.

Precision@K особенно важна для бизнес-задачи, потому что банк обычно делает предложение не всем клиентам, а верхнему сегменту с наибольшим score.

## Запуск ноутбука

jupyter nbconvert --to notebook --execute notebooks/bank_products_recommendation.ipynb --output bank_products_recommendation_executed.ipynb --ExecutePreprocessor.timeout=-1

## Запуск MLflow

bash mlflow/run_mlflow.sh

MLflow будет доступен на порту 5000.

## Запуск API локально

uvicorn api.main:app --host 0.0.0.0 --port 8000

Проверка:

curl http://localhost:8000/health

Endpoint для рекомендации:

POST /recommend

Endpoint метрик:

GET /metrics

## Docker

Сборка образа:

docker build -t bank-products-api .

Запуск контейнера:

docker run -p 8000:8000 bank-products-api

## Мониторинг

Метрики Prometheus доступны по адресу `/metrics`.

Описание мониторинга находится в файле `monitoring/monitoring.md`.

## Воспроизводимость

Все основные зависимости зафиксированы в `requirements.txt`. Для воспроизводимости экспериментов используется `random_state=42`.
