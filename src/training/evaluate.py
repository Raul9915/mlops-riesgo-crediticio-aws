"""
Evaluación sobre el set de TEST (capa Gold). Corre como ProcessingStep en SageMaker Pipelines.

Escribe evaluation.json con métricas de discriminación, calibración y negocio:
  * ROC-AUC, PR-AUC (la clase positiva es ~7 %), Brier, KS (métrica clásica en riesgo crediticio)
  * Umbral que maximiza F1, y la tasa de captura del 10 % de clientes con mayor riesgo
El ConditionStep del pipeline lee "metrics.auc.value" para decidir si registra el modelo.
"""
import argparse
import glob
import json
import os
import tarfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)


def cargar(model_dir: str):
    tar = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(tar):  # en SageMaker el modelo llega comprimido
        with tarfile.open(tar) as t:
            try:
                t.extractall(model_dir, filter="data")
            except TypeError:
                t.extractall(model_dir)
    with open(os.path.join(model_dir, "feature_spec.json")) as fh:
        spec = json.load(fh)
    return joblib.load(os.path.join(model_dir, "model.joblib")), spec


def metricas(y: np.ndarray, p: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, umb = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    i = int(np.argmax(f1))
    top10 = p >= np.quantile(p, 0.9)
    return {
        "auc": {"value": round(float(roc_auc_score(y, p)), 4)},
        "pr_auc": {"value": round(float(average_precision_score(y, p)), 4)},
        "ks": {"value": round(float(np.max(tpr - fpr)), 4)},
        "brier": {"value": round(float(brier_score_loss(y, p)), 4)},
        "umbral_f1": {"value": round(float(umb[i]), 4), "f1": round(float(f1[i]), 4),
                      "precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4)},
        "captura_top10pct": {"value": round(float(y[top10].sum() / y.sum()), 4)},
        "n_test": {"value": int(len(y))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/ml/processing/model")
    ap.add_argument("--test-dir", default="/opt/ml/processing/test")
    ap.add_argument("--output-dir", default="/opt/ml/processing/evaluation")
    a = ap.parse_args()

    modelo, spec = cargar(a.model_dir)
    archivos = glob.glob(os.path.join(a.test_dir, "**", "*.csv"), recursive=True)
    df = pd.concat((pd.read_csv(f) for f in archivos), ignore_index=True)
    y = df[spec["target"]].astype(int).to_numpy()
    p = modelo.predict_proba(df[spec["features_num"] + spec["features_cat"]])[:, 1]

    reporte = {"metrics": metricas(y, p)}
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(a.output_dir, "evaluation.json"), "w") as fh:
        json.dump(reporte, fh, indent=2)
    print(json.dumps(reporte, indent=2))


if __name__ == "__main__":
    main()
