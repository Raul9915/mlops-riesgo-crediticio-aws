# Imagen de inferencia: sirve en SageMaker real-time endpoint (puerto 8080, /ping, /invocations)
# y en Kubernetes/EKS (/health, /predict). Se publica en Amazon ECR.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/opt/ml/model \
    PORT=8080

WORKDIR /app
COPY docker/requirements-inference.txt .
RUN pip install --no-cache-dir -r requirements-inference.txt

COPY src/__init__.py src/__init__.py
COPY src/features/__init__.py src/features/reglas.py src/features/
COPY src/inference/ src/inference/
COPY docker/serve.sh /app/serve.sh
RUN chmod +x /app/serve.sh && useradd --uid 1001 --create-home appuser

# En Kubernetes el modelo se monta/descarga en /opt/ml/model; SageMaker lo descomprime ahí mismo.
# Para pruebas locales se puede "hornear" el modelo:  docker build --build-arg MODEL_SRC=artifacts/model ...
ARG MODEL_SRC=""
COPY ${MODEL_SRC:-docker/empty}/ /opt/ml/model/
RUN chown -R appuser /opt/ml/model

USER appuser
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/ping')"

# SageMaker ejecuta el contenedor como "docker run <imagen> serve": serve.sh ignora el argumento
ENTRYPOINT ["/app/serve.sh"]
