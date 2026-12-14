"""Compila la definición del SageMaker Pipeline sin cuenta de AWS (moto simula S3/STS)."""
import json
import sys
from pathlib import Path

import pytest

moto = pytest.importorskip("moto")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))


@pytest.fixture
def aws_falso(monkeypatch):
    for k, v in {"AWS_DEFAULT_REGION": "us-east-1", "AWS_ACCESS_KEY_ID": "testing",
                 "AWS_SECRET_ACCESS_KEY": "testing", "SAGEMAKER_SUPPRESS_V2_WARNING": "1"}.items():
        monkeypatch.setenv(k, v)
    with moto.mock_aws():
        import boto3
        boto3.client("s3").create_bucket(Bucket="demo-bucket")
        yield


def test_definicion_del_pipeline(aws_falso):
    from sagemaker_pipeline import construir_pipeline

    d = json.loads(construir_pipeline("arn:aws:iam::123456789012:role/sm", "demo-bucket", "us-east-1").definition())
    assert [s["Name"] for s in d["Steps"]] == ["ETLMedallionSpark", "Entrenamiento", "Evaluacion", "AUCSuficiente"]
    cond = next(s for s in d["Steps"] if s["Type"] == "Condition")
    assert cond["Arguments"]["ElseSteps"][0]["Type"] == "Fail"
    assert {p["Name"] for p in d["Parameters"]} == {"InputData", "UmbralAUC", "TrainingInstance"}
