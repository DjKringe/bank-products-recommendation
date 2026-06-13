import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Рекомендации банковских продуктов

Цель проекта — построить базовую рекомендательную модель, которая по данным о клиентах банка предлагает продукты, которые клиент может приобрести в следующем периоде.

В проекте используются данные о клиентах и их банковских продуктах за несколько месяцев.  
Основная идея решения: определить, какие продукты клиент ещё не имеет, и предсказать вероятность покупки каждого продукта на основе клиентских признаков.
""")

md("## 1. Импорт библиотек и загрузка данных")

code("""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier

import joblib

RANDOM_STATE = 42

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

PRODUCT_COLS = [
    "ind_ahor_fin_ult1", "ind_aval_fin_ult1", "ind_cco_fin_ult1",
    "ind_cder_fin_ult1", "ind_cno_fin_ult1", "ind_ctju_fin_ult1",
    "ind_ctma_fin_ult1", "ind_ctop_fin_ult1", "ind_ctpp_fin_ult1",
    "ind_deco_fin_ult1", "ind_deme_fin_ult1", "ind_dela_fin_ult1",
    "ind_ecue_fin_ult1", "ind_fond_fin_ult1", "ind_hip_fin_ult1",
    "ind_plan_fin_ult1", "ind_pres_fin_ult1", "ind_reca_fin_ult1",
    "ind_tjcr_fin_ult1", "ind_valo_fin_ult1", "ind_viv_fin_ult1",
    "ind_nomina_ult1", "ind_nom_pens_ult1", "ind_recibo_ult1",
]

eda = pd.read_parquet(DATA_DIR / "eda_sample.parquet")
data = pd.read_parquet(DATA_DIR / "recent_data.parquet")
month_stats = pd.read_csv(DATA_DIR / "month_stats.csv")
product_stats = pd.read_csv(DATA_DIR / "product_stats.csv")

print("EDA sample:", eda.shape)
print("Recent data:", data.shape)
display(eda.head())
""")

md("## 2. Первичный анализ данных")

code("""
display(eda.info())
display(eda.describe(include="all").T.head(30))
""")

code("""
missing = eda.isna().mean().sort_values(ascending=False)
display(missing.head(20))

plt.figure(figsize=(8, 5))
missing.head(15).sort_values().plot(kind="barh")
plt.title("Доля пропусков по признакам")
plt.xlabel("Доля пропусков")
plt.ylabel("Признак")
plt.show()
""")

md("""
В данных есть клиентские признаки, даты наблюдений и 24 бинарных признака банковских продуктов.  
Для моделирования важно аккуратно обработать пропуски: числовые признаки можно заполнить медианой, категориальные — значением `unknown`.
""")

code("""
month_stats["fecha_dato"] = pd.to_datetime(month_stats["fecha_dato"])

plt.figure(figsize=(10, 5))
plt.plot(month_stats["fecha_dato"], month_stats["rows"], marker="o", label="Количество записей")
plt.plot(month_stats["fecha_dato"], month_stats["clients"], marker="o", label="Количество клиентов")
plt.title("Динамика количества записей и клиентов по месяцам")
plt.xlabel("Месяц")
plt.ylabel("Количество")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.show()

display(month_stats)
""")

code("""
product_stats = product_stats.sort_values("count", ascending=False)

plt.figure(figsize=(10, 8))
plt.barh(product_stats["product"], product_stats["count"])
plt.gca().invert_yaxis()
plt.title("Популярность банковских продуктов")
plt.xlabel("Количество клиентов с продуктом")
plt.ylabel("Продукт")
plt.show()

display(product_stats)
""")

md("""
### Выводы EDA

Самые распространённые продукты — текущие счета, дебетовые/зарплатные продукты и связанные с ними сервисы.  
Редкие продукты, например гарантии или отдельные инвестиционные продукты, сложнее предсказывать из-за малого количества положительных примеров.

Для первой версии MVP логично построить модель для одного из наиболее популярных и бизнес-понятных продуктов, а затем расширить подход на остальные продукты.
""")

md("## 3. Постановка задачи моделирования")

md("""
В качестве целевого продукта для baseline я выбрала `ind_recibo_ult1`, то есть дебетовый/платёжный продукт.  
Это один из массовых продуктов, поэтому для него достаточно положительных примеров.

Задача формулируется как бинарная классификация: предсказать, будет ли у клиента этот продукт в следующем месяце.  
Для MVP такая постановка подходит, потому что позволяет быстро получить воспроизводимую модель и метрики качества.
""")

code("""
target_product = "ind_recibo_ult1"

# Берём последний доступный месяц как целевой период,
# а предыдущий месяц — как признаки для обучения.
data["fecha_dato"] = pd.to_datetime(data["fecha_dato"])
months = sorted(data["fecha_dato"].dropna().unique())

print("Месяцы в рабочем датасете:")
for m in months:
    print(m)

prev_month = months[-2]
target_month = months[-1]

print("Месяц признаков:", prev_month)
print("Целевой месяц:", target_month)

prev_df = data[data["fecha_dato"] == prev_month].copy()
target_df = data[data["fecha_dato"] == target_month][["ncodpers", target_product]].copy()

model_df = prev_df.merge(
    target_df,
    on="ncodpers",
    how="inner",
    suffixes=("", "_next")
)

target_col = f"{target_product}_next"

print("Размер model_df:", model_df.shape)
print("Среднее значение target:", model_df[target_col].mean())
display(model_df.head())
""")

md("## 4. Подготовка признаков")

code("""
feature_cols = [
    "ind_empleado",
    "pais_residencia",
    "sexo",
    "age",
    "ind_nuevo",
    "antiguedad",
    "indrel",
    "indrel_1mes",
    "tiprel_1mes",
    "indresi",
    "indext",
    "canal_entrada",
    "indfall",
    "cod_prov",
    "nomprov",
    "ind_actividad_cliente",
    "renta",
    "segmento",
] + PRODUCT_COLS

X = model_df[feature_cols].copy()
y = model_df[target_col].astype(int)

# Привожу числовые признаки к числовому типу
numeric_cols = ["age", "antiguedad", "renta", "ind_nuevo", "indrel", "cod_prov", "ind_actividad_cliente"] + PRODUCT_COLS
categorical_cols = [col for col in feature_cols if col not in numeric_cols]

for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

for col in categorical_cols:
    X[col] = X[col].astype("object").fillna("unknown")

for col in numeric_cols:
    X[col] = X[col].fillna(X[col].median())

print("Количество признаков:", len(feature_cols))
print("Положительный класс:", y.mean())
""")

code("""
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=30), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=50,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced_subsample",
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)

pipeline.fit(X_train, y_train)

pred_proba = pipeline.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, pred_proba)
pr_auc = average_precision_score(y_test, pred_proba)

print("ROC-AUC:", roc_auc)
print("PR-AUC:", pr_auc)
""")

md("""
## 5. Метрики

Для задачи рекомендации банковского продукта важны:

- `ROC-AUC` — показывает способность модели ранжировать клиентов по вероятности покупки продукта;
- `PR-AUC` — полезна при несбалансированных классах, когда положительных примеров меньше;
- top-k precision — бизнесовая метрика: насколько точно модель выбирает верхнюю аудиторию для предложения продукта.

В реальном банке модель обычно не предлагает продукт всем клиентам, а выбирает ограниченный сегмент. Поэтому top-k метрика ближе к прикладной задаче.
""")

code("""
def precision_at_k(y_true, scores, k=0.1):
    n = int(len(y_true) * k)
    order = np.argsort(scores)[::-1][:n]
    return np.asarray(y_true)[order].mean()

for k in [0.01, 0.05, 0.10, 0.20]:
    print(f"Precision@{int(k*100)}%:", precision_at_k(y_test, pred_proba, k))
""")

md("## 6. Сохранение модели")

code("""
model_path = MODEL_DIR / "bank_product_recommender.pkl"
joblib.dump(
    {
        "model": pipeline,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "target_product": target_product,
    },
    model_path,
)

print("Модель сохранена:", model_path)
""")

md("## 7. Пример инференса")

code("""
loaded = joblib.load(model_path)
loaded_model = loaded["model"]

sample = X_test.head(5)
sample_scores = loaded_model.predict_proba(sample)[:, 1]

result = sample.copy()
result["recommendation_score"] = sample_scores
result["recommended_product"] = target_product

display(result[["recommended_product", "recommendation_score"]].head())
""")

md("""
## Итоговый вывод

В проекте была подготовлена базовая рекомендательная модель для банковского продукта `ind_recibo_ult1`.  
Я использовала данные за предыдущий месяц для предсказания наличия продукта в следующем месяце. Такой подход позволяет имитировать реальную задачу: на основании текущего состояния клиента определить, какой продукт ему стоит предложить.

Модель показывает качество выше случайного ранжирования по ROC-AUC и позволяет ранжировать клиентов по вероятности покупки продукта.  
Для MVP этого достаточно: банк может выбрать верхний процент клиентов с самым высоким score и направить им персональное предложение.

Дальнейшее развитие:
- построить отдельные модели для каждого продукта;
- учитывать именно новые покупки, а не только наличие продукта;
- добавить временные признаки по нескольким месяцам;
- использовать более сложные модели, например CatBoost или LightGBM;
- развернуть модель в API и настроить мониторинг распределений входных признаков и prediction score.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.10",
    },
}

with open("notebooks/bank_products_recommendation.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("notebooks/bank_products_recommendation.ipynb создан")
