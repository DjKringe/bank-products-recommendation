from pathlib import Path
from typing import Dict, List, Any

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response


MODEL_PATH = Path("models/bank_product_recommender.pkl")

app = FastAPI(
    title="Bank Product Recommendation API",
    description="API для рекомендации банковского продукта клиенту",
    version="1.0.0",
)

REQUEST_COUNT = Counter(
    "recommendation_requests_total",
    "Total number of recommendation requests",
)

PREDICTION_LATENCY = Histogram(
    "recommendation_prediction_latency_seconds",
    "Prediction latency in seconds",
)

MODEL = None


class ClientFeatures(BaseModel):
    ind_empleado: str | None = None
    pais_residencia: str | None = None
    sexo: str | None = None
    age: float | None = None
    ind_nuevo: float | None = None
    antiguedad: float | None = None
    indrel: float | None = None
    indrel_1mes: str | None = None
    tiprel_1mes: str | None = None
    indresi: str | None = None
    indext: str | None = None
    canal_entrada: str | None = None
    indfall: str | None = None
    cod_prov: float | None = None
    nomprov: str | None = None
    ind_actividad_cliente: float | None = None
    renta: float | None = None
    segmento: str | None = None

    ind_ahor_fin_ult1: int = 0
    ind_aval_fin_ult1: int = 0
    ind_cco_fin_ult1: int = 0
    ind_cder_fin_ult1: int = 0
    ind_cno_fin_ult1: int = 0
    ind_ctju_fin_ult1: int = 0
    ind_ctma_fin_ult1: int = 0
    ind_ctop_fin_ult1: int = 0
    ind_ctpp_fin_ult1: int = 0
    ind_deco_fin_ult1: int = 0
    ind_deme_fin_ult1: int = 0
    ind_dela_fin_ult1: int = 0
    ind_ecue_fin_ult1: int = 0
    ind_fond_fin_ult1: int = 0
    ind_hip_fin_ult1: int = 0
    ind_plan_fin_ult1: int = 0
    ind_pres_fin_ult1: int = 0
    ind_reca_fin_ult1: int = 0
    ind_tjcr_fin_ult1: int = 0
    ind_valo_fin_ult1: int = 0
    ind_viv_fin_ult1: int = 0
    ind_nomina_ult1: int = 0
    ind_nom_pens_ult1: int = 0
    ind_recibo_ult1: int = 0


@app.on_event("startup")
def load_model():
    global MODEL
    MODEL = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_path": str(MODEL_PATH),
    }


@app.post("/recommend")
def recommend(client: ClientFeatures) -> Dict[str, Any]:
    REQUEST_COUNT.inc()

    with PREDICTION_LATENCY.time():
        payload = client.model_dump()
        df = pd.DataFrame([payload])

        model = MODEL["model"]
        feature_cols = MODEL["feature_cols"]
        target_product = MODEL["target_product"]

        df = df.reindex(columns=feature_cols)
        score = float(model.predict_proba(df)[0, 1])

    return {
        "recommended_product": target_product,
        "score": score,
        "recommendation": score >= 0.5,
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
