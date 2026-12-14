"""
Monitoreo de drift con PSI (Population Stability Index).

Compara la distribución de las features en entrenamiento (baseline.csv del modelo)
con la de los datos recientes (p. ej. las features registradas por la API). Convención usada en riesgo crediticio:
    PSI < 0.10  estable | 0.10-0.25  alerta | > 0.25  drift (reentrenar)

Opcional: --cloudwatch publica el PSI máximo como métrica personalizada, para que una
alarma de CloudWatch dispare el reentrenamiento (SageMaker Pipeline) automáticamente.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

EPS = 1e-6


def psi_numerica(base: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    cortes = np.unique(np.quantile(base.dropna(), np.linspace(0, 1, bins + 1)))
    if len(cortes) < 3:
        return 0.0
    cortes[0], cortes[-1] = -np.inf, np.inf
    b = np.histogram(base, cortes)[0] / len(base) + EPS
    a = np.histogram(actual, cortes)[0] / len(actual) + EPS
    return float(np.sum((a - b) * np.log(a / b)))


def psi_categorica(base: pd.Series, actual: pd.Series) -> float:
    cats = set(base.unique()) | set(actual.unique())
    b = base.value_counts(normalize=True).reindex(cats, fill_value=0) + EPS
    a = actual.value_counts(normalize=True).reindex(cats, fill_value=0) + EPS
    return float(np.sum((a - b) * np.log(a / b)))


def estado(psi: float) -> str:
    return "estable" if psi < 0.10 else ("alerta" if psi < 0.25 else "drift")


def reporte_drift(base: pd.DataFrame, actual: pd.DataFrame, num: list, cat: list) -> dict:
    res = {}
    for c in num:
        if base[c].nunique() <= 2:  # banderas 0/1: se tratan como categóricas
            res[c] = psi_categorica(base[c].astype(str), actual[c].astype(str))
        else:
            res[c] = psi_numerica(base[c].dropna(), actual[c].dropna())
    for c in cat:
        res[c] = psi_categorica(base[c].astype(str), actual[c].astype(str))
    psi_max = max(res.values())
    return {"psi_max": round(psi_max, 4), "estado_global": estado(psi_max),
            "features": {k: {"psi": round(v, 4), "estado": estado(v)} for k, v in res.items()}}


def publicar_cloudwatch(psi_max: float, endpoint: str):
    import boto3
    boto3.client("cloudwatch").put_metric_data(
        Namespace="RiesgoCrediticio/Monitoreo",
        MetricData=[{"MetricName": "PSIMax", "Value": psi_max,
                     "Dimensions": [{"Name": "Endpoint", "Value": endpoint}]}],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts/model", help="contiene baseline.csv y feature_spec.json")
    ap.add_argument("--actual", required=True)
    ap.add_argument("--out", default="artifacts/drift_report.json")
    ap.add_argument("--cloudwatch", action="store_true")
    ap.add_argument("--endpoint", default="riesgo-crediticio")
    a = ap.parse_args()

    with open(os.path.join(a.model_dir, "feature_spec.json")) as fh:
        spec = json.load(fh)
    rep = reporte_drift(pd.read_csv(os.path.join(a.model_dir, "baseline.csv")), pd.read_csv(a.actual),
                        spec["features_num"], spec["features_cat"])
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=2)
    print(json.dumps(rep, indent=2))
    if a.cloudwatch:
        publicar_cloudwatch(rep["psi_max"], a.endpoint)
    sys.exit(2 if rep["estado_global"] == "drift" else 0)  # código 2 = drift (útil en CI/Airflow)


if __name__ == "__main__":
    main()
