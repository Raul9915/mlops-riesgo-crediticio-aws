"""Pruebas del ETL Medallion en Spark y de la paridad Spark vs pandas (training-serving skew)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession

from src.features import reglas as R
from src.features.spark_etl import bronze, gold, silver, split_estratificado, validar_contrato

FIXTURE = Path(__file__).parent / "fixtures" / "muestra_kaggle.csv"
KAGGLE = Path(__file__).resolve().parents[1] / "data" / "raw" / "cs-training.csv"


@pytest.fixture(scope="module")
def spark():
    s = SparkSession.builder.master("local[1]").appName("tests").config("spark.ui.enabled", "false").getOrCreate()
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


@pytest.fixture(scope="module")
def capas(spark):
    b = bronze(spark, str(FIXTURE))
    s, calidad = silver(b)
    return b, s, calidad, gold(s)


def test_bronze_renombra_y_agrega_metadatos(capas):
    b = capas[0]
    assert {"id", "target", "edad", "ingreso_mensual", "fecha_ingesta", "archivo_origen"} <= set(b.columns)
    assert b.count() == 18


def test_reporte_de_calidad(capas):
    c = capas[2]
    assert c["duplicados_eliminados"] == 1        # fila 16 = fila 3
    assert c["edad_invalida_eliminada"] == 2      # edad 0 y 107
    assert c["filas_codigo_atraso_96_98"] == 2    # filas 11 y 17
    assert c["filas_uso_rotativo_anomalo"] == 1   # 2340
    assert c["filas_ingreso_faltante_o_cero"] == 3
    assert c["filas_silver"] == 15


def test_silver_corrige_ratio_cuando_falta_ingreso(capas):
    fila = capas[1].filter("id = 7").first()
    assert fila.ingreso_mensual is None and fila.ratio_deuda is None
    assert fila.deuda_monto == 5710                # el "ratio" era en realidad el monto de deuda
    assert fila.flag_ingreso_faltante == 1


def test_silver_topes(capas):
    s = {r.id: r for r in capas[1].collect()}
    assert s[15].ingreso_mensual == R.INGRESO_TOPE
    assert s[18].ratio_deuda == R.RATIO_DEUDA_TOPE
    assert s[9].dependientes == 0 and s[9].flag_dependientes_faltante == 1


def test_contrato_detecta_datos_rotos(spark, capas):
    roto = capas[1].limit(3).withColumn("target", capas[1]["target"] * 0 + 5)
    with pytest.raises(ValueError, match="target_sin_nulos_y_binario"):
        validar_contrato(roto)


def test_split_estratificado_sin_solapamiento(capas):
    train, test = split_estratificado(capas[3], 0.8, seed=1)
    ids_tr = {r.id for r in train.select("id").collect()}
    ids_te = {r.id for r in test.select("id").collect()}
    assert not ids_tr & ids_te and len(ids_tr | ids_te) == capas[3].count()


def _comparar(spark_gold: pd.DataFrame, crudo: pd.DataFrame):
    pandas_gold = R.preparar_para_modelo(crudo).assign(id=crudo["id"].values).set_index("id")
    spark_gold = spark_gold.set_index("id").loc[pandas_gold.index]
    for c in R.FEATURES_NUM:
        a, b = spark_gold[c].astype(float).to_numpy(), pandas_gold[c].astype(float).to_numpy()
        assert np.allclose(a, b, equal_nan=True), f"Diferencia Spark vs pandas en '{c}'"
    assert (spark_gold["tramo_edad"] == pandas_gold["tramo_edad"]).all()


def test_paridad_spark_pandas_fixture(capas):
    """Lo que ve el modelo al entrenar (Spark) == lo que ve en producción (pandas/API)."""
    g = capas[3].toPandas()
    crudo = pd.read_csv(FIXTURE).rename(columns=R.RENOMBRAR)
    crudo = crudo.rename(columns={crudo.columns[0]: "id"})
    _comparar(g, crudo[crudo["id"].isin(g["id"])])


@pytest.mark.skipif(not KAGGLE.exists(), reason="requiere data/raw/cs-training.csv (make data)")
def test_paridad_spark_pandas_datos_reales(spark):
    crudo = pd.read_csv(KAGGLE, nrows=5000)
    crudo.to_csv("/tmp/muestra_kaggle_real.csv", index=False)
    g = gold(silver(bronze(spark, "/tmp/muestra_kaggle_real.csv"))[0]).toPandas()
    crudo = crudo.rename(columns=R.RENOMBRAR).rename(columns={crudo.columns[0]: "id"})
    _comparar(g, crudo[crudo["id"].isin(g["id"])])
