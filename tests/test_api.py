"""Pruebas de la API (rutas de Kubernetes y SageMaker) con un modelo entrenado al vuelo."""
import importlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.features import reglas as R
from src.training.train import modelo_principal

SOLICITANTE = {"uso_credito_rotativo": 0.45, "edad": 41, "atrasos_30_59": 1, "atrasos_60_89": 0,
               "atrasos_90_mas": 0, "ratio_deuda": 0.35, "ingreso_mensual": 5200,
               "lineas_credito_abiertas": 8, "prestamos_inmobiliarios": 1, "dependientes": 2}


def _crudo_aleatorio(n, rng):
    return pd.DataFrame({
        "uso_credito_rotativo": rng.random(n), "edad": rng.integers(21, 90, n),
        "atrasos_30_59": rng.poisson(0.4, n), "atrasos_60_89": rng.poisson(0.2, n),
        "atrasos_90_mas": rng.poisson(0.2, n), "ratio_deuda": rng.random(n),
        "ingreso_mensual": np.where(rng.random(n) < 0.2, np.nan, rng.integers(1000, 15000, n)),
        "lineas_credito_abiertas": rng.integers(0, 20, n), "prestamos_inmobiliarios": rng.integers(0, 3, n),
        "dependientes": rng.integers(0, 4, n),
    })


@pytest.fixture(scope="module")
def mp():
    m = pytest.MonkeyPatch()
    yield m
    m.undo()


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    crudo = _crudo_aleatorio(600, rng)
    X = R.preparar_para_modelo(crudo)
    y = ((crudo["atrasos_90_mas"] > 0) | (crudo["uso_credito_rotativo"] > 0.8)).astype(int)
    m = modelo_principal(R.FEATURES_NUM, R.FEATURES_CAT, 0.1, 50, 15, 0.0).fit(X, y)
    d = tmp_path_factory.mktemp("model")
    joblib.dump(m, d / "model.joblib")
    return d


@pytest.fixture(scope="module")
def client(model_dir, mp):
    mp.setenv("MODEL_DIR", str(model_dir))
    import src.inference.app as app_mod
    importlib.reload(app_mod)
    return TestClient(app_mod.app)


def test_health_y_ping(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ping").status_code == 200


def test_predict_lote(client):
    r = client.post("/predict", json={"solicitantes": [SOLICITANTE, {**SOLICITANTE, "atrasos_90_mas": 4}]})
    assert r.status_code == 200
    preds = r.json()["predicciones"]
    assert len(preds) == 2 and all(0 <= p["probabilidad_mora_grave_2a"] <= 1 for p in preds)


def test_datos_sucios_como_en_kaggle(client):
    """Ingreso y dependientes faltantes, y códigos 98: la API los trata igual que el ETL."""
    sucio = {**SOLICITANTE, "ingreso_mensual": None, "dependientes": None,
             "atrasos_30_59": 98, "atrasos_60_89": 98, "atrasos_90_mas": 98, "ratio_deuda": 3400}
    r = client.post("/predict", json={"solicitantes": [sucio]})
    assert r.status_code == 200


def test_invocations_formato_sagemaker(client):
    r = client.post("/invocations", json=SOLICITANTE)
    assert r.status_code == 200 and len(r.json()["predicciones"]) == 1


def test_validacion_de_entrada(client):
    assert client.post("/predict", json={"solicitantes": [{**SOLICITANTE, "edad": -3}]}).status_code == 422


def test_handlers_contenedor_sklearn_sagemaker(model_dir, monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))  # como en el contenedor
    sys.modules.pop("inference_sagemaker", None)
    import inference_sagemaker as h

    m = h.model_fn(str(model_dir))
    X = h.input_fn(json.dumps({"solicitantes": [SOLICITANTE]}), "application/json")
    cuerpo, tipo = h.output_fn(h.predict_fn(X, m), "application/json")
    assert tipo == "application/json" and len(json.loads(cuerpo)["predicciones"]) == 1
