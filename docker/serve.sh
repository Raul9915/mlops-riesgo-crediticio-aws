#!/bin/sh
# Punto de entrada compatible con SageMaker ("serve") y Kubernetes.
set -e
WORKERS="${WORKERS:-2}"
exec uvicorn src.inference.app:app --host 0.0.0.0 --port "${PORT:-8080}" --workers "$WORKERS"
