# MLOps en AWS · Riesgo crediticio con datos reales de Kaggle

![CI](https://github.com/Raul9915/mlops-riesgo-crediticio-aws/actions/workflows/ci.yml/badge.svg)

Este proyecto predice la probabilidad de que un cliente caiga en **mora grave (90 días o más) en los próximos 2 años**. Usa el dataset real **[Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit)** de Kaggle: 150 000 clientes con datos sucios (nulos, códigos de sistema, outliers y duplicados).

Cubre todo el ciclo de vida de un modelo en producción:

- **Datos crudos** → ETL Medallion con **Spark / Glue** (Bronze → Silver → Gold) → reporte de calidad y contrato de datos.
- **Entrenamiento y evaluación** en **SageMaker Pipelines**, con un *quality gate* antes de registrar el modelo en el **Model Registry**.
- **Despliegue** en **batch** y en **real time**, con **SageMaker endpoint** o **Kubernetes/EKS**.
- **Monitoreo de drift** y **reentrenamiento** programado.
- **Infraestructura** definida en **Terraform** y **CI/CD** en **Bitbucket**.

## Resultados

| Métrica (test, 30 031 clientes) | Baseline (logística) | **Gradient Boosting** |
|---|---|---|
| ROC-AUC | 0.852 | **0.865** |
| PR-AUC (tasa base 6.7 %) | 0.377 | **0.388** |
| KS | — | **0.575** |
| Captura de malos en el top 10 % de riesgo | — | **54 %** |

Como referencia, el primer puesto de la competencia en Kaggle obtuvo un AUC de alrededor de 0.869.

En la práctica, si el área de cobranzas revisa solo al 10 % de clientes con mayor riesgo, encuentra a más de la mitad de los que van a caer en mora grave.

## Tratamiento de datos

El detalle completo está en **[`reports/calidad_datos.md`](reports/calidad_datos.md)**. En resumen:

| Problema detectado | Tratamiento |
|---|---|
| 609 filas duplicadas | Se eliminan |
| Edad 0 o mayor que 100 | Se descarta el registro |
| Códigos **96/98** en los contadores de atraso (269 filas) | Se pasan a nulo y se marcan con una bandera |
| Utilización de crédito hasta **50 708** (lo normal es 0–1) | Si es > 10, se pasa a nulo y se marca |
| **19.8 %** sin ingreso y `DebtRatio` que en esas filas es un **monto**, no un ratio | Se separan `deuda_monto` y `ratio_deuda`; el ingreso se imputa dentro del modelo (sin fuga de datos) |
| Ingresos de hasta 3 M al mes | Se aplica un tope de 100 000 |
| Clases desbalanceadas (6.7 %) | Split estratificado; se usan PR-AUC, KS y un umbral óptimo |

Además, el ETL valida un **contrato de datos**: si los datos de la capa Silver no lo cumplen, el job se detiene.

## Arquitectura

```mermaid
flowchart LR
    K[Kaggle API] --> L[(S3 landing)]
    subgraph "ETL Medallion · Spark (Glue / EMR / SageMaker Processing)"
        L --> B[(Bronze<br/>crudo + metadatos)]
        B --> S[(Silver<br/>limpio + banderas<br/>+ contrato de datos)]
        S --> G[(Gold<br/>features + train/test)]
        S -.-> Q[Reporte de calidad]
    end
    subgraph "SageMaker Pipeline"
        G --> T[Training Job<br/>baseline vs GBM]
        T --> E[Evaluación<br/>AUC · KS · PR-AUC]
        E --> C{AUC ≥ 0.85?}
        C -- sí --> R[(Model Registry)]
        C -- no --> X[Fail]
    end
    subgraph Serving
        R --> I[Imagen en ECR]
        I --> EP[SageMaker endpoint]
        I --> EKS[EKS + HPA]
        R --> BT[Batch scoring]
    end
    EP & EKS & BT --> M[Drift PSI → CloudWatch → SNS]
    EV[EventBridge] --> T
```

## Decisiones de ingeniería

- **Sin diferencias entre entrenamiento y producción.** Las reglas de limpieza y features viven en un solo módulo (`src/features/reglas.py`). Spark lo usa para entrenar y la API lo usa en producción. Un test compara las dos implementaciones con **5 000 filas reales** y exige que den exactamente el mismo resultado.
- **La API acepta datos crudos.** Puedes enviarle un cliente sin ingreso o con códigos 98, igual que llegaría desde el sistema origen.
- **Un solo script de Spark para cuatro entornos:** local, Glue, `PySparkProcessor` de SageMaker y EMR.
- **El modelo lleva su propio contrato.** `feature_spec.json` viaja con el modelo y lo usan la evaluación, la inferencia y el monitoreo.
- **Una imagen Docker, dos destinos.** Expone `/ping` y `/invocations` para SageMaker, y `/health` y `/predict` para Kubernetes.
- **Costo controlado.** EKS y el reentrenamiento programado vienen apagados por defecto. Todo el flujo se puede correr en local sin costo.

## Cómo ejecutarlo

### 1. En local (costo cero)

Requisitos: Python 3.10 u 3.11, Java 11 o superior y una cuenta de Kaggle con las reglas de la competencia aceptadas.

```bash
python -m venv .venv && source .venv/bin/activate
make setup
make data       # descarga cs-training.csv y cs-test.csv con la API de Kaggle
make all        # ETL Medallion -> train -> evaluate -> batch (101 503 clientes) -> drift
make test       # 24 tests: reglas, ETL, paridad Spark/pandas, API, drift y pipeline
make serve      # http://localhost:8080/docs
```

Ejemplo con un cliente sin ingreso declarado:

```bash
curl -X POST localhost:8080/predict -H "Content-Type: application/json" -d '{
  "solicitantes": [{"uso_credito_rotativo":0.9,"edad":29,"atrasos_30_59":2,"atrasos_60_89":1,
                    "atrasos_90_mas":0,"ratio_deuda":3400,"ingreso_mensual":null,
                    "lineas_credito_abiertas":6,"prestamos_inmobiliarios":0,"dependientes":null}]}'
```

### 2. En AWS

```bash
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
make tf-init && make tf-apply
python data/download_kaggle.py --s3 s3://$(cd infra/terraform && terraform output -raw bucket)/landing/
make pipeline                                                     # SageMaker Pipeline completo
aws glue start-job-run --job-name riesgo-crediticio-dev-etl-medallion   # (opcional) mismo ETL en Glue
```

> ⚠️ Al terminar, ejecuta **`make tf-destroy`** y elimina los endpoints de SageMaker para no generar costos.

### 3. CI/CD con Bitbucket

- En cada pull request: lint, tests y `terraform plan`.
- En `main`: además, un `apply` **manual**, el push de la imagen a ECR y la ejecución del SageMaker Pipeline.

## Estructura

```
├── data/download_kaggle.py         # descarga desde la API de Kaggle (y sube a S3)
├── reports/calidad_datos.md        # perfilado, decisiones de limpieza e importancia de features
├── src/
│   ├── features/reglas.py          # reglas de negocio: única fuente de verdad
│   ├── features/spark_etl.py       # Medallion Bronze/Silver/Gold + contrato de datos
│   ├── training/train.py           # baseline vs GBM (script mode de SageMaker)
│   ├── training/evaluate.py        # AUC, KS, PR-AUC, umbral F1, captura top 10 %
│   ├── inference/app.py            # FastAPI (SageMaker + Kubernetes)
│   ├── inference_sagemaker.py      # handlers del contenedor SKLearn gestionado
│   ├── batch_scoring.py            # scoring de cartera con deciles de riesgo
│   └── monitoring/drift.py         # PSI + métrica en CloudWatch
├── pipelines/sagemaker_pipeline.py
├── docker/ · k8s/ · infra/terraform/
├── tests/                          # incluye fixture con casos sucios estilo Kaggle
└── bitbucket-pipelines.yml
```

## Datos y licencia

Los datos pertenecen a la competencia *Give Me Some Credit* (Credit Fusion y Kaggle, 2011). Sus reglas **no permiten redistribuirlos**, por eso no se incluyen en el repositorio y se descargan con `make data`.

---
**Autor:** Raúl Mendoza Sotomayor · [LinkedIn](https://www.linkedin.com/in/raul-mendoza-sotomayor)
