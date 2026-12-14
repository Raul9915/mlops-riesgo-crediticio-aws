"""
ETL con PySpark en arquitectura Medallion:

  BRONZE  datos crudos de Kaggle tal cual llegan + nombres en español + metadatos de ingesta (parquet)
  SILVER  datos limpios: duplicados, registros inválidos, códigos 96/98, outliers, ingresos faltantes,
          banderas de calidad y validación de un "contrato" de datos (parquet)
  GOLD    features para el modelo + split train/test estratificado (CSV para SageMaker y parquet)

El mismo script corre en local, como job de AWS Glue, como PySparkProcessor de SageMaker
o en EMR (spark-submit). Además deja un reporte de calidad de datos en JSON.
"""
import argparse
import json
import sys
from datetime import datetime, timezone

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

try:  # local / tests
    from src.features import reglas as R
except ImportError:  # Glue (--extra-py-files) / SageMaker (submit_py_files)
    import reglas as R  # type: ignore


def _clip_sup(c, tope):
    return F.when(c > tope, F.lit(tope)).otherwise(c)


def _clip_inf_cero(c):
    return F.when(c < 0, F.lit(0.0)).otherwise(c)


# ------------------------------------------------------------------ BRONZE
def bronze(spark: SparkSession, ruta_csv: str) -> DataFrame:
    raw = spark.read.csv(ruta_csv, header=True, inferSchema=True)
    raw = raw.withColumnRenamed(raw.columns[0], "id")  # la primera columna de Kaggle no tiene nombre
    for viejo, nuevo in R.RENOMBRAR.items():
        raw = raw.withColumnRenamed(viejo, nuevo)
    return (raw.withColumn("fecha_ingesta", F.lit(datetime.now(timezone.utc).isoformat()))
               .withColumn("archivo_origen", F.input_file_name()))


# ------------------------------------------------------------------ SILVER
def silver(df: DataFrame) -> tuple[DataFrame, dict]:
    calidad = {"filas_bronze": df.count()}

    df = df.dropDuplicates(R.COLS_ENTRADA + [R.TARGET])
    calidad["duplicados_eliminados"] = calidad["filas_bronze"] - df.count()

    validas = (F.col("edad") >= R.EDAD_MIN) & (F.col("edad") <= R.EDAD_MAX)
    calidad["edad_invalida_eliminada"] = df.filter(~validas).count()
    df = df.filter(validas)

    for c in R.COLS_ENTRADA:
        df = df.withColumn(c, F.col(c).cast("double"))

    es_codigo = [F.col(c).isin(R.CODIGOS_ATRASO_INVALIDOS) for c in R.COLS_ATRASO]
    df = df.withColumn("flag_codigo_atraso", F.coalesce((es_codigo[0] | es_codigo[1] | es_codigo[2]).cast("int"), F.lit(0)))
    for c in R.COLS_ATRASO:
        df = df.withColumn(c, F.when(F.col(c).isin(R.CODIGOS_ATRASO_INVALIDOS), F.lit(None)).otherwise(F.col(c)))

    anomalo = F.col("uso_credito_rotativo") > R.USO_ROTATIVO_MAX_VALIDO
    df = (df.withColumn("flag_uso_anomalo", F.coalesce(anomalo.cast("int"), F.lit(0)))
            .withColumn("uso_credito_rotativo", F.when(anomalo, F.lit(None)).otherwise(F.col("uso_credito_rotativo"))))

    sin_ingreso = F.col("ingreso_mensual").isNull() | (F.col("ingreso_mensual") <= 0)
    df = (df.withColumn("flag_ingreso_faltante", sin_ingreso.cast("int"))
            .withColumn("deuda_monto", F.when(sin_ingreso, F.col("ratio_deuda"))
                                         .otherwise(F.col("ratio_deuda") * F.col("ingreso_mensual")))
            .withColumn("ingreso_mensual", F.when(sin_ingreso, F.lit(None)).otherwise(F.col("ingreso_mensual")))
            .withColumn("ratio_deuda", F.when(sin_ingreso, F.lit(None)).otherwise(F.col("ratio_deuda")))
            .withColumn("ingreso_mensual", _clip_sup(F.col("ingreso_mensual"), R.INGRESO_TOPE))
            .withColumn("ratio_deuda", _clip_sup(F.col("ratio_deuda"), R.RATIO_DEUDA_TOPE))
            .withColumn("flag_dependientes_faltante", F.col("dependientes").isNull().cast("int"))
            .withColumn("dependientes", F.coalesce(F.col("dependientes"), F.lit(0.0))))

    resumen = df.agg(
        F.count("*").alias("filas_silver"),
        F.sum("flag_codigo_atraso").alias("filas_codigo_atraso_96_98"),
        F.sum("flag_uso_anomalo").alias("filas_uso_rotativo_anomalo"),
        F.sum("flag_ingreso_faltante").alias("filas_ingreso_faltante_o_cero"),
        F.sum("flag_dependientes_faltante").alias("filas_dependientes_faltante"),
        F.avg(R.TARGET).alias("tasa_mora_grave"),
    ).first().asDict()
    calidad.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in resumen.items()})
    validar_contrato(df)
    return df, calidad


def validar_contrato(df: DataFrame):
    """Contrato de datos de la capa Silver: si algo no cumple, el job falla (no se entrena con datos rotos)."""
    reglas = {
        "target_sin_nulos_y_binario": ~F.col(R.TARGET).isin(0, 1) | F.col(R.TARGET).isNull(),
        "edad_en_rango": (F.col("edad") < R.EDAD_MIN) | (F.col("edad") > R.EDAD_MAX),
        "sin_codigos_96_98": F.greatest(*[F.coalesce(F.col(c), F.lit(0)) for c in R.COLS_ATRASO]) >= 96,
        "uso_rotativo_valido": F.col("uso_credito_rotativo") > R.USO_ROTATIVO_MAX_VALIDO,
        "ingreso_positivo": F.col("ingreso_mensual") <= 0,
        "id_unico": F.lit(False),
    }
    fallas = {k: df.filter(cond).count() for k, cond in reglas.items()}
    fallas["id_unico"] = df.count() - df.select("id").distinct().count()
    rotas = {k: v for k, v in fallas.items() if v}
    if rotas:
        raise ValueError(f"Contrato de datos Silver incumplido: {rotas}")


# ------------------------------------------------------------------ GOLD
def gold(df: DataFrame) -> DataFrame:
    a30, a60, a90 = (F.col(c) for c in ["atrasos_30_59", "atrasos_60_89", "atrasos_90_mas"])
    tramo = F.lit("desconocido")
    for lo, hi, etiqueta in reversed(R.TRAMOS_EDAD):
        tramo = F.when((F.col("edad") >= lo) & (F.col("edad") < hi), F.lit(etiqueta)).otherwise(tramo)
    g = (df.withColumn("ingreso_log", F.log1p("ingreso_mensual"))
           .withColumn("deuda_monto_log", F.log1p(_clip_inf_cero(F.col("deuda_monto"))))
           .withColumn("ingreso_por_dependiente", F.col("ingreso_mensual") / (F.col("dependientes") + 1))
           .withColumn("total_atrasos", a30 + a60 + a90)
           .withColumn("atrasos_ponderados", a30 + 2 * a60 + 3 * a90)
           .withColumn("lineas_no_inmobiliarias",
                       _clip_inf_cero(F.col("lineas_credito_abiertas") - F.col("prestamos_inmobiliarios")))
           .withColumn("tramo_edad", tramo))
    return g.select("id", *R.FEATURES_NUM, *R.FEATURES_CAT, R.TARGET)


def split_estratificado(df: DataFrame, frac_train: float = 0.8, seed: int = 42):
    train = df.sampleBy(R.TARGET, fractions={0: frac_train, 1: frac_train}, seed=seed)
    test = df.join(train.select("id"), on="id", how="left_anti")
    return train, test


# ------------------------------------------------------------------ utilidades
def escribir_json(ruta: str, datos: dict):
    texto = json.dumps(datos, indent=2, ensure_ascii=False)
    if ruta.startswith("s3://"):
        import boto3
        bucket, _, key = ruta[5:].partition("/")
        boto3.client("s3").put_object(Bucket=bucket, Key=key, Body=texto.encode())
    else:
        import os
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        with open(ruta, "w", encoding="utf-8") as fh:
            fh.write(texto)


def _leer_args():
    try:
        from awsglue.utils import getResolvedOptions  # type: ignore
        a = getResolvedOptions(sys.argv, ["input", "output"])
        return a["input"], a["output"]
    except ImportError:
        ap = argparse.ArgumentParser()
        ap.add_argument("--input", required=True, help="cs-training.csv (local o s3://)")
        ap.add_argument("--output", required=True, help="raíz del lago (local o s3://)")
        a, _ = ap.parse_known_args()
        return a.input, a.output


def main():
    entrada, salida = _leer_args()
    salida = salida.rstrip("/")
    spark = SparkSession.builder.appName("etl-riesgo-crediticio").getOrCreate()

    b = bronze(spark, entrada)
    b.write.mode("overwrite").parquet(f"{salida}/bronze/creditos")

    s, calidad = silver(spark.read.parquet(f"{salida}/bronze/creditos"))
    s.write.mode("overwrite").parquet(f"{salida}/silver/creditos")

    g = gold(spark.read.parquet(f"{salida}/silver/creditos"))
    g.write.mode("overwrite").parquet(f"{salida}/gold/features")
    train, test = split_estratificado(g)
    # CSV para que el contenedor sklearn de SageMaker lo lea sin dependencias extra
    train.drop("id").coalesce(1).write.mode("overwrite").option("header", True).csv(f"{salida}/gold/train")
    test.drop("id").coalesce(1).write.mode("overwrite").option("header", True).csv(f"{salida}/gold/test")

    calidad.update({"filas_train": train.count(), "filas_test": test.count(),
                    "generado": datetime.now(timezone.utc).isoformat()})
    escribir_json(f"{salida}/reportes/calidad_datos.json", calidad)
    print(json.dumps(calidad, indent=2, ensure_ascii=False))
    spark.stop()


if __name__ == "__main__":
    main()
