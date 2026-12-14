"""
Descarga el dataset "Give Me Some Credit" de Kaggle.
https://www.kaggle.com/competitions/GiveMeSomeCredit

Requisitos (una sola vez):
  1. Crear cuenta en Kaggle y aceptar las reglas de la competencia (botón "Join / Late Submission").
  2. Kaggle > Settings > API > "Create New Token"  -> guarda kaggle.json en ~/.kaggle/kaggle.json
  3. pip install kaggle

Uso:
    python data/download_kaggle.py                 # deja data/raw/cs-training.csv
    python data/download_kaggle.py --s3 s3://<bucket>/bronze/landing/   # y lo sube a S3

Nota de licencia: las reglas de la competencia no permiten redistribuir los datos,
por eso el CSV NO se versiona en el repositorio (está en .gitignore).
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETENCIA = "GiveMeSomeCredit"
DESTINO = Path("data/raw")


def descargar():
    DESTINO.mkdir(parents=True, exist_ok=True)
    if (DESTINO / "cs-training.csv").exists():
        print("Ya existe data/raw/cs-training.csv")
        return
    try:
        subprocess.run(["kaggle", "competitions", "download", "-c", COMPETENCIA, "-p", str(DESTINO)], check=True)
    except FileNotFoundError:
        sys.exit("No se encontró el CLI de Kaggle. Instala con: pip install kaggle")
    for z in DESTINO.glob("*.zip"):
        with zipfile.ZipFile(z) as fh:
            fh.extractall(DESTINO)
        z.unlink()
    print("Archivos:", sorted(p.name for p in DESTINO.iterdir()))


def subir_s3(uri: str):
    import boto3
    bucket, _, prefijo = uri.removeprefix("s3://").partition("/")
    boto3.client("s3").upload_file(str(DESTINO / "cs-training.csv"), bucket, f"{prefijo.rstrip('/')}/cs-training.csv")
    print(f"Subido a {uri.rstrip('/')}/cs-training.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3", default=None)
    a = ap.parse_args()
    descargar()
    if a.s3:
        subir_s3(a.s3)
