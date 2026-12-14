"""
Definición del SageMaker Pipeline (SDK v2):

    [ETL Medallion: PySparkProcessor] -> [Entrenamiento: SKLearn] -> [Evaluación] -> ¿AUC >= umbral?
                                                                                 ├─ sí -> Registrar en Model Registry (PendingManualApproval)
                                                                                 └─ no -> Fallar el pipeline

Uso:
    python pipelines/sagemaker_pipeline.py --role-arn <arn> --bucket <bucket> --upsert          # crea/actualiza
    python pipelines/sagemaker_pipeline.py --role-arn <arn> --bucket <bucket> --upsert --start  # y ejecuta
    python pipelines/sagemaker_pipeline.py --role-arn <arn> --bucket <bucket> --definition      # solo imprime el JSON
"""
import argparse
import json
from pathlib import Path

import boto3
from sagemaker import image_uris
from sagemaker.inputs import TrainingInput
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.spark.processing import PySparkProcessor
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import CacheConfig, ProcessingStep, TrainingStep

RAIZ = Path(__file__).resolve().parents[1]
SKLEARN_VERSION = "1.4-2"  # contenedor oficial de SageMaker (scikit-learn 1.4.2)
PIPELINE_NAME = "riesgo-crediticio-pipeline"
MODEL_PACKAGE_GROUP = "riesgo-crediticio"


def construir_pipeline(role_arn: str, bucket: str, region: str | None = None) -> Pipeline:
    boto_sess = boto3.Session(region_name=region) if region else boto3.Session()
    sess = PipelineSession(boto_session=boto_sess, default_bucket=bucket)
    cache = CacheConfig(enable_caching=True, expire_after="P7D")

    # ---------- Parámetros (se pueden cambiar en cada ejecución) ----------
    p_input = ParameterString("InputData", default_value=f"s3://{bucket}/landing/cs-training.csv")
    p_umbral = ParameterFloat("UmbralAUC", default_value=0.85)
    p_instancia = ParameterString("TrainingInstance", default_value="ml.m5.large")

    base = f"s3://{bucket}/pipeline"
    lago = f"s3://{bucket}/lake"

    # ---------- 1. ETL Medallion con Spark (bronze -> silver -> gold) ----------
    spark = PySparkProcessor(
        base_job_name="rc-etl", framework_version="3.3", role=role_arn,
        instance_count=1, instance_type="ml.m5.xlarge", sagemaker_session=sess,
        max_runtime_in_seconds=1800,
    )
    step_features = ProcessingStep(
        name="ETLMedallionSpark",
        step_args=spark.run(
            submit_app=str(RAIZ / "src/features/spark_etl.py"),
            submit_py_files=[str(RAIZ / "src/features/reglas.py")],
            arguments=["--input", p_input, "--output", lago],
        ),
        cache_config=cache,
    )

    # ---------- 2. Entrenamiento ----------
    estimator = SKLearn(
        entry_point="train.py", source_dir=str(RAIZ / "src/training"),
        framework_version=SKLEARN_VERSION, py_version="py3",
        role=role_arn, instance_type=p_instancia, instance_count=1,
        hyperparameters={"learning-rate": 0.05, "max-iter": 500, "max-leaf-nodes": 31, "l2": 1.0},
        metric_definitions=[{"Name": "validation:auc", "Regex": r"validation:auc=([0-9\.]+)"}],
        output_path=f"{base}/modelos", sagemaker_session=sess,
    )
    step_train = TrainingStep(
        name="Entrenamiento",
        step_args=estimator.fit({"train": TrainingInput(f"{lago}/gold/train/", content_type="text/csv")}),
        depends_on=[step_features],
        cache_config=cache,
    )

    # ---------- 3. Evaluación ----------
    evaluador = SKLearnProcessor(
        framework_version=SKLEARN_VERSION, role=role_arn, instance_type="ml.m5.large",
        instance_count=1, base_job_name="rc-eval", sagemaker_session=sess,
    )
    eval_report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    step_eval = ProcessingStep(
        name="Evaluacion",
        step_args=evaluador.run(
            code=str(RAIZ / "src/training/evaluate.py"),
            inputs=[
                ProcessingInput(source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
                                destination="/opt/ml/processing/model"),
                ProcessingInput(source=f"{lago}/gold/test/", destination="/opt/ml/processing/test"),
            ],
            outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
        ),
        property_files=[eval_report],
        depends_on=[step_features],
    )

    # ---------- 4. Registro condicional en el Model Registry ----------
    metricas = ModelMetrics(model_statistics=MetricsSource(
        s3_uri=Join(on="/", values=[
            step_eval.arguments["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["S3Uri"],
            "evaluation.json"]),
        content_type="application/json",
    ))
    # El SDK v2 solo registra la imagen sklearn 1.4-2 con alcance "training", pero el contenedor
    # oficial de SageMaker es el mismo para entrenar y servir: se pasa la URI explícitamente.
    imagen_sklearn = image_uris.retrieve("sklearn", sess.boto_region_name, version=SKLEARN_VERSION,
                                         py_version="py3", instance_type="ml.m5.large", image_scope="training")
    modelo = SKLearnModel(
        model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
        image_uri=imagen_sklearn,
        role=role_arn, entry_point="inference_sagemaker.py",
        source_dir=str(RAIZ / "src"), framework_version=SKLEARN_VERSION,  # incluye features/reglas.py
        sagemaker_session=sess,
    )
    step_registro = ModelStep(
        name="RegistrarModelo",
        step_args=modelo.register(
            content_types=["application/json"], response_types=["application/json"],
            inference_instances=["ml.t2.medium", "ml.m5.large"], transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_PACKAGE_GROUP, approval_status="PendingManualApproval",
            model_metrics=metricas,
        ),
    )
    step_fallo = FailStep(
        name="AUCInsuficiente",
        error_message=Join(on=" ", values=["AUC del modelo por debajo del umbral", p_umbral]),
    )
    step_condicion = ConditionStep(
        name="AUCSuficiente",
        conditions=[ConditionGreaterThanOrEqualTo(
            left=JsonGet(step_name=step_eval.name, property_file=eval_report, json_path="metrics.auc.value"),
            right=p_umbral,
        )],
        if_steps=[step_registro],
        else_steps=[step_fallo],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[p_input, p_umbral, p_instancia],
        steps=[step_features, step_train, step_eval, step_condicion],
        sagemaker_session=sess,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role-arn", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--region", default=None)
    ap.add_argument("--upsert", action="store_true")
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--definition", action="store_true")
    a = ap.parse_args()

    pipeline = construir_pipeline(a.role_arn, a.bucket, a.region)
    if a.definition:
        print(json.dumps(json.loads(pipeline.definition()), indent=2))
    if a.upsert:
        pipeline.upsert(role_arn=a.role_arn)
        print(f"Pipeline '{PIPELINE_NAME}' creado/actualizado")
    if a.start:
        ejecucion = pipeline.start()
        print(f"Ejecución iniciada: {ejecucion.arn}")


if __name__ == "__main__":
    main()
