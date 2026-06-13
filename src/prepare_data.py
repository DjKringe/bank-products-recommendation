import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/train_ver2.csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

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

CLIENT_COLS = [
    "fecha_dato", "ncodpers", "ind_empleado", "pais_residencia", "sexo",
    "age", "fecha_alta", "ind_nuevo", "antiguedad", "indrel",
    "indrel_1mes", "tiprel_1mes", "indresi", "indext", "canal_entrada",
    "indfall", "cod_prov", "nomprov", "ind_actividad_cliente",
    "renta", "segmento",
]

USECOLS = CLIENT_COLS + PRODUCT_COLS

print("Читаю данные кусками...")

chunks = []
month_stats = []
product_stats = None

for i, chunk in enumerate(pd.read_csv(RAW_PATH, usecols=USECOLS, chunksize=500_000, low_memory=False)):
    print(f"chunk {i + 1}")

    chunk["fecha_dato"] = pd.to_datetime(chunk["fecha_dato"], errors="coerce")

    for col in PRODUCT_COLS:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0).astype("int8")

    # месячная статистика
    monthly = (
        chunk.groupby("fecha_dato")
        .agg(
            rows=("ncodpers", "size"),
            clients=("ncodpers", "nunique"),
            active_clients=("ind_actividad_cliente", lambda x: pd.to_numeric(x, errors="coerce").fillna(0).sum()),
        )
        .reset_index()
    )
    month_stats.append(monthly)

    # статистика продуктов
    current_product_stats = chunk[PRODUCT_COLS].sum().to_frame("count")
    product_stats = current_product_stats if product_stats is None else product_stats.add(current_product_stats, fill_value=0)

    # сохраняем только последние месяцы для модели, чтобы не держать 13 млн строк
    recent = chunk[chunk["fecha_dato"] >= "2016-04-28"].copy()
    if len(recent) > 0:
        chunks.append(recent)

recent_data = pd.concat(chunks, ignore_index=True)

month_stats_df = pd.concat(month_stats, ignore_index=True).groupby("fecha_dato").sum().reset_index()
product_stats_df = product_stats.reset_index().rename(columns={"index": "product"})
product_stats_df["count"] = product_stats_df["count"].astype(int)

print("Размер recent_data:", recent_data.shape)

recent_data.to_parquet(PROCESSED_DIR / "recent_data.parquet", index=False)
month_stats_df.to_csv(PROCESSED_DIR / "month_stats.csv", index=False)
product_stats_df.to_csv(PROCESSED_DIR / "product_stats.csv", index=False)

# Для ноутбука создаём небольшую EDA-выборку
eda_sample = recent_data.sample(min(200_000, len(recent_data)), random_state=42)
eda_sample.to_parquet(PROCESSED_DIR / "eda_sample.parquet", index=False)

print("Готово:")
print(PROCESSED_DIR / "recent_data.parquet")
print(PROCESSED_DIR / "eda_sample.parquet")
print(PROCESSED_DIR / "month_stats.csv")
print(PROCESSED_DIR / "product_stats.csv")
