# Reporte de calidad de datos · Give Me Some Credit (Kaggle)

Este reporte lo genera `src/features/spark_etl.py`, que además escribe `lake/reportes/calidad_datos.json` en cada ejecución. Los valores corresponden a `cs-training.csv`, con 150 000 filas y 11 columnas.

## 1. Hallazgos del perfilado (capa Bronze)

| # | Problema | Evidencia | Decisión (capa Silver) |
|---|---|---|---|
| 1 | Filas duplicadas | 609 filas idénticas en todas las columnas | Eliminar (`dropDuplicates`) |
| 2 | Edad inválida | Hay edad = 0 y edades > 100 | Descartar el registro (fuera de [18, 100]) |
| 3 | Códigos de sistema en los contadores de atraso | 269 filas con **96 o 98** a la vez en los 3 contadores (el máximo real es 17) | Pasar a nulo y marcar con `flag_codigo_atraso` |
| 4 | Utilización del crédito rotativo absurda | La mediana es 0.15, pero el máximo llega a **50 708**; 241 filas > 10 | Si es > 10, es un error de captura: pasar a nulo y marcar con `flag_uso_anomalo` |
| 5 | Ingreso mensual faltante | 29 731 nulos (19.8 %) y 1 634 con ingreso = 0 | Pasar a nulo, marcar con `flag_ingreso_faltante` e imputar la mediana **dentro** del pipeline del modelo |
| 6 | `DebtRatio` mal definido cuando falta el ingreso | Mediana de **1 159** sin ingreso frente a 0.30 con ingreso: en esas filas el campo guarda el **monto** de deuda | Separar en `deuda_monto` (siempre válido) y `ratio_deuda` (nulo si no hay ingreso) |
| 7 | Ingresos extremos | Máximo de 3 008 750 al mes | Tope fijo de 100 000 |
| 8 | Ratio de deuda extremo | Máximo de 329 664 | Tope de 10 cuando sí es un ratio |
| 9 | Dependientes faltantes | 3 924 nulos (2.6 %) | Imputar 0 (no declarado) y marcar con `flag_dependientes_faltante` |
| 10 | Clases desbalanceadas | Solo el 6.7 % son positivos | Split **estratificado**; se reportan PR-AUC, KS y el umbral óptimo, no la *accuracy* |

## 2. Resultado de la limpieza

```json
{
  "filas_bronze": 150000,
  "duplicados_eliminados": 609,
  "edad_invalida_eliminada": 14,
  "filas_silver": 149377,
  "filas_codigo_atraso_96_98": 225,
  "filas_uso_rotativo_anomalo": 241,
  "filas_ingreso_faltante_o_cero": 30830,
  "filas_dependientes_faltante": 3825,
  "tasa_mora_grave": 0.067,
  "filas_train": 119346,
  "filas_test": 30031
}
```

Los conteos de las filas 3 y 9 bajan respecto a la sección 1 porque se calculan después de eliminar los duplicados.

## 3. Contrato de datos (Silver)

Si alguna de estas reglas falla, el job se detiene y no se entrena con datos rotos:

- `target` no tiene nulos y solo vale 0 o 1
- la edad está en [18, 100]
- no quedan códigos 96 o 98
- la utilización rotativa es ≤ 10
- el ingreso, si existe, es > 0
- el `id` es único

## 4. Features creadas (Gold)

| Feature | Lógica | Importancia (permutación, ΔAUC) |
|---|---|---|
| `atrasos_ponderados` | atrasos 30-59 + 2 × atrasos 60-89 + 3 × atrasos 90+ | **2.º lugar** (0.036) |
| `total_atrasos` | Suma de los tres contadores | 3.º (0.016) |
| `deuda_monto_log` | log(1 + monto de deuda) | 5.º (0.006) |
| `ingreso_log`, `ingreso_por_dependiente` | Transformaciones del ingreso | — |
| `lineas_no_inmobiliarias` | Líneas abiertas − préstamos inmobiliarios | — |
| `tramo_edad` | 18-29, 30-44, 45-59, 60+ | — |
| 4 banderas de calidad | Señalan dónde se corrigió el dato | — |

La variable más importante es `uso_credito_rotativo` (0.084). Tres de las cinco features más importantes son **creadas**, no originales.

## 5. Paridad entre entrenamiento y producción

Las reglas están en un único módulo (`src/features/reglas.py`). Spark lo usa al entrenar y pandas lo usa en la API. El test `test_paridad_spark_pandas_datos_reales` comprueba con 5 000 filas reales que ambas implementaciones generan **exactamente las mismas features**.
