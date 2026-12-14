"""
Scoring BATCH: puntúa una cartera completa de solicitantes/clientes y la ordena por riesgo.

Acepta datos CRUDOS de Kaggle (cs-test.csv o cs-training.csv) y aplica las mismas reglas
que la API. Pensado para correr programado (EventBridge, Airflow, Step Functions o un
CronJob de Kubernetes) o como SageMaker Batch Transform.
"""
import argparse
import os

import joblib
import pandas as pd

from src.features.reglas import RENOMBRAR, preparar_para_modelo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts/model")
    ap.add_argument("--input", default="data/raw/cs-test.csv")
    ap.add_argument("--out", default="artifacts/cartera_puntuada.csv")
    ap.add_argument("--umbral", type=float, default=0.19)
    ap.add_argument("--features-out", default="artifacts/features_produccion.csv",
                    help="features que vio el modelo, para el monitoreo de drift")
    a = ap.parse_args()

    modelo = joblib.load(os.path.join(a.model_dir, "model.joblib"))
    df = pd.read_csv(a.input).rename(columns=RENOMBRAR)
    df = df.rename(columns={df.columns[0]: "id"})
    X = preparar_para_modelo(df)
    df["probabilidad_mora_grave_2a"] = modelo.predict_proba(X)[:, 1].round(4)
    df["riesgo"] = (df["probabilidad_mora_grave_2a"] >= a.umbral).map({True: "alto", False: "bajo"})
    df["decil_riesgo"] = pd.qcut(df["probabilidad_mora_grave_2a"].rank(method="first"), 10,
                                 labels=range(1, 11)).astype(int)
    df = df.sort_values("probabilidad_mora_grave_2a", ascending=False)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df[["id", "probabilidad_mora_grave_2a", "riesgo", "decil_riesgo"]].to_csv(a.out, index=False)
    X.to_csv(a.features_out, index=False)
    print(f"{len(df):,} registros puntuados | alto riesgo: {(df.riesgo == 'alto').mean():.1%} -> {a.out}")


if __name__ == "__main__":
    main()
