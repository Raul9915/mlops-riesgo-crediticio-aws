"""
Handlers para el contenedor oficial SKLearn de SageMaker (despliegue desde el Model Registry
sin construir imagen propia). source_dir = src/, así que features/reglas.py viaja con el modelo.
"""
import json
import os

import joblib
import pandas as pd

from features.reglas import preparar_para_modelo


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError(f"Content-Type no soportado: {content_type}")
    data = json.loads(body)
    if isinstance(data, dict):
        data = data.get("solicitantes", [data])
    return preparar_para_modelo(pd.DataFrame(data))


def predict_fn(X, model):
    return model.predict_proba(X)[:, 1]


def output_fn(proba, accept="application/json"):
    umbral = float(os.environ.get("UMBRAL_RIESGO", "0.19"))
    return json.dumps({"predicciones": [
        {"probabilidad_mora_grave_2a": round(float(p), 4), "riesgo": "alto" if p >= umbral else "bajo"}
        for p in proba]}), accept
