"""
Entrenamiento en "script mode": corre igual en local y como SageMaker Training Job.

  * Lee la capa GOLD (train) y detecta las features desde el propio CSV:
    columnas de texto = categóricas, el resto = numéricas.
  * Imputación (mediana) DENTRO del pipeline de sklearn: se ajusta solo con train, sin fuga.
  * Compara un baseline (regresión logística) con el modelo principal (gradient boosting).
  * Guarda en el modelo su "contrato" (feature_spec.json) para que inferencia y monitoreo lo usen.

Variables que inyecta SageMaker: SM_CHANNEL_TRAIN, SM_MODEL_DIR.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "target"


def leer_csvs(carpeta: str) -> pd.DataFrame:
    archivos = sorted(glob.glob(os.path.join(carpeta, "**", "*.csv"), recursive=True))
    if not archivos:
        raise FileNotFoundError(f"No hay CSV en {carpeta}")
    return pd.concat((pd.read_csv(a) for a in archivos), ignore_index=True)


def detectar_features(df: pd.DataFrame) -> tuple[list, list]:
    cols = [c for c in df.columns if c not in (TARGET, "id")]
    cat = [c for c in cols if df[c].dtype == object]
    return [c for c in cols if c not in cat], cat


def preprocesador(num, cat, escalar=False):
    pasos_num = [("imputar", SimpleImputer(strategy="median"))]
    if escalar:
        pasos_num.append(("escalar", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(pasos_num), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def modelo_principal(num, cat, learning_rate, max_iter, max_leaf_nodes, l2):
    clf = HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_iter=max_iter, max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2, early_stopping=True, validation_fraction=0.1, random_state=42,
    )
    return Pipeline([("pre", preprocesador(num, cat)), ("clf", clf)])


def modelo_baseline(num, cat):
    return Pipeline([("pre", preprocesador(num, cat, escalar=True)),
                     ("clf", LogisticRegression(max_iter=2000))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--max-leaf-nodes", type=int, default=31)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data/lake/gold/train"))
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "artifacts/model"))
    a = ap.parse_args()

    df = leer_csvs(a.train)
    num, cat = detectar_features(df)
    X, y = df[num + cat], df[TARGET].astype(int)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    resultados = {}
    for nombre, m in {"baseline_logistica": modelo_baseline(num, cat),
                      "gradient_boosting": modelo_principal(num, cat, a.learning_rate, a.max_iter,
                                                            a.max_leaf_nodes, a.l2)}.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_val)[:, 1]
        resultados[nombre] = {"auc": round(roc_auc_score(y_val, p), 4),
                              "pr_auc": round(average_precision_score(y_val, p), 4)}
        print(f"{nombre}: validation:auc={resultados[nombre]['auc']} pr_auc={resultados[nombre]['pr_auc']}")
    # Línea que captura SageMaker con metric_definitions
    print(f"validation:auc={resultados['gradient_boosting']['auc']}")

    final = modelo_principal(num, cat, a.learning_rate, a.max_iter, a.max_leaf_nodes, a.l2).fit(X, y)
    Path(a.model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(final, os.path.join(a.model_dir, "model.joblib"))
    X.to_csv(os.path.join(a.model_dir, "baseline.csv"), index=False)  # referencia para drift
    spec = {"features_num": num, "features_cat": cat, "target": TARGET,
            "validacion": resultados, "n_train": int(len(df)), "tasa_positivos": round(float(y.mean()), 4)}
    with open(os.path.join(a.model_dir, "feature_spec.json"), "w") as fh:
        json.dump(spec, fh, indent=2)
    print(json.dumps(spec["validacion"], indent=2))


if __name__ == "__main__":
    main()
