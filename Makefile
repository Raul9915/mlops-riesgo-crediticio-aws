.PHONY: setup data etl train evaluate batch drift serve test docker-build docker-run kind-deploy tf-init tf-plan tf-apply tf-destroy pipeline clean

PY ?= python
IMG ?= riesgo-crediticio-inferencia:local

setup:            ## Instala dependencias (usar Python 3.10/3.11 en un venv)
	$(PY) -m pip install -r requirements.txt

# ---------------- Flujo local (costo cero) ----------------
data:             ## Descarga Give Me Some Credit desde Kaggle (requiere ~/.kaggle/kaggle.json)
	$(PY) data/download_kaggle.py

etl:              ## ETL Medallion con Spark: bronze -> silver -> gold + reporte de calidad
	$(PY) -m src.features.spark_etl --input data/raw/cs-training.csv --output data/lake

train:            ## Entrena baseline + gradient boosting
	$(PY) src/training/train.py --train data/lake/gold/train --model-dir artifacts/model

evaluate:         ## Evalúa sobre el set de test (AUC, KS, PR-AUC, umbral)
	$(PY) src/training/evaluate.py --model-dir artifacts/model --test-dir data/lake/gold/test --output-dir artifacts/evaluation

batch:            ## Scoring batch del set de test de Kaggle (cs-test.csv, sin etiqueta)
	$(PY) -m src.batch_scoring --input data/raw/cs-test.csv

drift:            ## Drift (PSI) entre entrenamiento y los datos puntuados en batch
	$(PY) src/monitoring/drift.py --model-dir artifacts/model --actual artifacts/features_produccion.csv

serve:            ## API local en http://localhost:8080/docs
	MODEL_DIR=artifacts/model uvicorn src.inference.app:app --port 8080 --reload

test:
	$(PY) -m pytest -q

all: etl train evaluate batch drift

# ---------------- Docker / Kubernetes ----------------
docker-build:
	docker build -f docker/Dockerfile --build-arg MODEL_SRC=artifacts/model -t $(IMG) .

docker-run:
	docker run --rm -p 8080:8080 $(IMG)

kind-deploy:      ## Despliegue local en kind (modelo horneado en la imagen)
	kind load docker-image $(IMG)
	kubectl apply -f k8s/service-hpa.yaml
	sed "s|IMAGE_URI|$(IMG)|" k8s/local/deployment-local.yaml | kubectl apply -f -
	@echo "Probar con: kubectl -n ml-serving port-forward svc/riesgo-crediticio-api 8080:80"

# ---------------- AWS ----------------
tf-init:
	cd infra/terraform && terraform init
tf-plan:
	cd infra/terraform && terraform plan
tf-apply:
	cd infra/terraform && terraform apply
tf-destroy:       ## IMPORTANTE: destruir al terminar para no generar costos
	cd infra/terraform && terraform destroy

pipeline:         ## Crea/actualiza y ejecuta el SageMaker Pipeline
	$(PY) pipelines/sagemaker_pipeline.py \
	  --role-arn $$(cd infra/terraform && terraform output -raw sagemaker_role_arn) \
	  --bucket $$(cd infra/terraform && terraform output -raw bucket) --upsert --start

clean:
	rm -rf data/lake artifacts spark-warehouse .pytest_cache
