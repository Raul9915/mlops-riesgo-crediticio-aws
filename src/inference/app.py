"""
API de inferencia (FastAPI). Una sola imagen Docker sirve para dos destinos:

  * SageMaker real-time endpoint  -> GET /ping y POST /invocations (puerto 8080)
  * Kubernetes (EKS / kind)       -> GET /health y POST /predict

Recibe los datos CRUDOS del solicitante (como vienen del sistema origen, incluso con
ingreso faltante o códigos 96/98) y aplica las MISMAS reglas de limpieza y features
que el ETL de Spark (src/features/reglas.py). Cada predicción se registra en JSON
para el monitoreo de drift.
"""
import json
import logging
import os
import time
from typing import List, Optional

import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.features.reglas import preparar_para_modelo

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/ml/model")
UMBRAL = float(os.environ.get("UMBRAL_RIESGO", "0.19"))  # umbral F1 de evaluate.py
MODEL_VERSION = os.environ.get("MODEL_VERSION", "local")

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("inferencia")


class Solicitante(BaseModel):
    uso_credito_rotativo: float = Field(ge=0, examples=[0.45], description="Saldo / límite de tarjetas y líneas")
    edad: int = Field(ge=0, le=120, examples=[41])
    atrasos_30_59: int = Field(ge=0, examples=[1])
    atrasos_60_89: int = Field(ge=0, examples=[0])
    atrasos_90_mas: int = Field(ge=0, examples=[0])
    ratio_deuda: float = Field(ge=0, examples=[0.35], description="Pagos de deuda / ingreso mensual")
    ingreso_mensual: Optional[float] = Field(default=None, ge=0, examples=[5200])
    lineas_credito_abiertas: int = Field(ge=0, examples=[8])
    prestamos_inmobiliarios: int = Field(ge=0, examples=[1])
    dependientes: Optional[int] = Field(default=None, ge=0, examples=[2])


class Lote(BaseModel):
    solicitantes: List[Solicitante]


app = FastAPI(title="Riesgo crediticio - inferencia", version="1.0.0")
_estado: dict = {}


def modelo():
    if "modelo" not in _estado:
        ruta = os.path.join(MODEL_DIR, "model.joblib")
        if not os.path.exists(ruta):
            raise HTTPException(503, f"Modelo no encontrado en {ruta}")
        _estado["modelo"] = joblib.load(ruta)
    return _estado["modelo"]


def predecir(registros: List[Solicitante]) -> dict:
    import pandas as pd

    t0 = time.perf_counter()
    X = preparar_para_modelo(pd.DataFrame([r.model_dump() for r in registros]))
    proba = modelo().predict_proba(X)[:, 1]
    res = [{"probabilidad_mora_grave_2a": round(float(p), 4),
            "riesgo": "alto" if p >= UMBRAL else "bajo"} for p in proba]
    log.info(json.dumps({"evento": "prediccion", "modelo": MODEL_VERSION, "n": len(res),
                         "latencia_ms": round((time.perf_counter() - t0) * 1000, 2),
                         "features": json.loads(X.to_json(orient="records")),
                         "proba": [r["probabilidad_mora_grave_2a"] for r in res]}))
    return {"modelo": MODEL_VERSION, "umbral": UMBRAL, "predicciones": res}


# ---- Kubernetes ----
@app.get("/health")
def health():
    modelo()
    return {"status": "ok", "modelo": MODEL_VERSION}


@app.post("/predict")
def predict(lote: Lote):
    return predecir(lote.solicitantes)


# ---- SageMaker ----
@app.get("/ping")
def ping():
    modelo()
    return {"status": "ok"}


@app.post("/invocations")
async def invocations(request: Request):
    cuerpo = await request.json()
    if isinstance(cuerpo, dict) and "solicitantes" in cuerpo:
        cuerpo = cuerpo["solicitantes"]
    if isinstance(cuerpo, dict):
        cuerpo = [cuerpo]
    return predecir([Solicitante(**r) for r in cuerpo])
