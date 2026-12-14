"""
Reglas de negocio y de calidad de datos: ÚNICA fuente de verdad.

Las usan:
  * spark_etl.py (Spark, para entrenar)            -> importa las constantes
  * la API de inferencia (pandas, en producción)   -> usa limpiar() y construir_features()

tests/test_paridad.py comprueba que Spark y pandas producen EXACTAMENTE las mismas
features. Así se evita el "training-serving skew" (que el modelo vea datos distintos
en producción de los que vio al entrenar).
"""
import numpy as np
import pandas as pd

# ---------------- Bronze: nombres originales de Kaggle -> español snake_case ----------------
RENOMBRAR = {
    "SeriousDlqin2yrs": "target",
    "RevolvingUtilizationOfUnsecuredLines": "uso_credito_rotativo",
    "age": "edad",
    "NumberOfTime30-59DaysPastDueNotWorse": "atrasos_30_59",
    "DebtRatio": "ratio_deuda",
    "MonthlyIncome": "ingreso_mensual",
    "NumberOfOpenCreditLinesAndLoans": "lineas_credito_abiertas",
    "NumberOfTimes90DaysLate": "atrasos_90_mas",
    "NumberRealEstateLoansOrLines": "prestamos_inmobiliarios",
    "NumberOfTime60-89DaysPastDueNotWorse": "atrasos_60_89",
    "NumberOfDependents": "dependientes",
}
COLS_ATRASO = ["atrasos_30_59", "atrasos_60_89", "atrasos_90_mas"]
COLS_ENTRADA = [c for c in RENOMBRAR.values() if c != "target"]

# ---------------- Silver: reglas de limpieza (hallazgos del perfilado) ----------------
EDAD_MIN, EDAD_MAX = 18, 100          # edad 0 o >100 = registro inválido -> se descarta
CODIGOS_ATRASO_INVALIDOS = [96, 98]   # 269 filas con 96/98 en los 3 contadores = código de sistema, no atrasos
USO_ROTATIVO_MAX_VALIDO = 10.0        # >10 (hasta 50 708) = error de captura -> nulo
INGRESO_TOPE = 100_000.0              # winsorización fija de ingresos extremos (hasta 3 M)
RATIO_DEUDA_TOPE = 10.0               # tope del ratio cuando sí es un ratio

# ---------------- Gold: features ----------------
TRAMOS_EDAD = [(18, 30, "18-29"), (30, 45, "30-44"), (45, 60, "45-59"), (60, 101, "60+")]
FEATURES_NUM = [
    "uso_credito_rotativo", "edad", "atrasos_30_59", "atrasos_60_89", "atrasos_90_mas",
    "ratio_deuda", "lineas_credito_abiertas", "prestamos_inmobiliarios", "dependientes",
    "ingreso_log", "deuda_monto_log", "ingreso_por_dependiente", "total_atrasos",
    "atrasos_ponderados", "lineas_no_inmobiliarias",
    "flag_ingreso_faltante", "flag_codigo_atraso", "flag_uso_anomalo", "flag_dependientes_faltante",
]
FEATURES_CAT = ["tramo_edad"]
TARGET = "target"


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Silver en pandas (idéntico a spark_etl.silver, salvo dedupe/filtro que solo aplican al entrenar)."""
    d = df.copy()
    for c in COLS_ENTRADA:
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)

    d["flag_codigo_atraso"] = d[COLS_ATRASO].isin(CODIGOS_ATRASO_INVALIDOS).any(axis=1).astype(int)
    for c in COLS_ATRASO:
        d.loc[d[c].isin(CODIGOS_ATRASO_INVALIDOS), c] = np.nan

    d["flag_uso_anomalo"] = (d["uso_credito_rotativo"] > USO_ROTATIVO_MAX_VALIDO).astype(int)
    d.loc[d["uso_credito_rotativo"] > USO_ROTATIVO_MAX_VALIDO, "uso_credito_rotativo"] = np.nan

    # Ingreso nulo o 0: el "DebtRatio" de Kaggle en esos casos es el MONTO de deuda, no un ratio
    sin_ingreso = d["ingreso_mensual"].isna() | (d["ingreso_mensual"] <= 0)
    d["flag_ingreso_faltante"] = sin_ingreso.astype(int)
    d["deuda_monto"] = np.where(sin_ingreso, d["ratio_deuda"], d["ratio_deuda"] * d["ingreso_mensual"])
    d.loc[sin_ingreso, ["ingreso_mensual", "ratio_deuda"]] = np.nan
    d["ingreso_mensual"] = d["ingreso_mensual"].clip(upper=INGRESO_TOPE)
    d["ratio_deuda"] = d["ratio_deuda"].clip(upper=RATIO_DEUDA_TOPE)

    d["flag_dependientes_faltante"] = d["dependientes"].isna().astype(int)
    d["dependientes"] = d["dependientes"].fillna(0)
    return d


def construir_features(d: pd.DataFrame) -> pd.DataFrame:
    """Gold en pandas. Los nulos que quedan (ingreso, atrasos) los imputa el pipeline del modelo."""
    f = d.copy()
    f["ingreso_log"] = np.log1p(f["ingreso_mensual"])
    f["deuda_monto_log"] = np.log1p(f["deuda_monto"].clip(lower=0))
    f["ingreso_por_dependiente"] = f["ingreso_mensual"] / (f["dependientes"] + 1)
    f["total_atrasos"] = f[COLS_ATRASO].sum(axis=1, min_count=3)
    f["atrasos_ponderados"] = f["atrasos_30_59"] + 2 * f["atrasos_60_89"] + 3 * f["atrasos_90_mas"]
    f["lineas_no_inmobiliarias"] = (f["lineas_credito_abiertas"] - f["prestamos_inmobiliarios"]).clip(lower=0)
    f["tramo_edad"] = None
    for lo, hi, etiqueta in TRAMOS_EDAD:
        f.loc[(f["edad"] >= lo) & (f["edad"] < hi), "tramo_edad"] = etiqueta
    f["tramo_edad"] = f["tramo_edad"].fillna("desconocido")
    return f


def preparar_para_modelo(df_crudo: pd.DataFrame) -> pd.DataFrame:
    return construir_features(limpiar(df_crudo))[FEATURES_NUM + FEATURES_CAT]
