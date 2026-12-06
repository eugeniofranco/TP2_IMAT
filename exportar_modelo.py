"""Exporta una versión del modelo registrado en MLflow a la carpeta "modelo/", para usarla en la app.

Uso: python exportar_modelo.py [versión]     (por defecto, la versión 1)
"""
import json
import logging
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
for nombre in ["mlflow", "mlflow.agent", "mlflow.agent.hint", "alembic"]:
    logging.getLogger(nombre).setLevel(logging.ERROR)

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

CARPETA = Path(__file__).resolve().parent
NOMBRE_REGISTRO = "TPI-moroso-o-cumplidor"
OBJETIVO = "default.payment.next.month"
SEMILLA = 42
COLUMNAS = (["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
            + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)])
CATEGORICAS = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def valores_iniciales():
    """Mediana (montos y edad) o código más frecuente (categorías) de los clientes de entrenamiento."""
    datos = pd.read_csv(CARPETA / "data" / "credit" / "UCI_Credit_Card.csv")
    # Misma separación que el notebook: 15 % de producción y, del resto, 20 % de evaluación
    desarrollo, _ = train_test_split(datos, test_size=0.15, stratify=datos[OBJETIVO], random_state=SEMILLA)
    entrenamiento, _ = train_test_split(desarrollo, test_size=0.20, stratify=desarrollo[OBJETIVO], random_state=SEMILLA)
    assert len(entrenamiento) == 20_400
    return {c: int(entrenamiento[c].mode()[0]) if c in CATEGORICAS else float(entrenamiento[c].median())
            for c in COLUMNAS}


def exportar(version):
    mlflow.set_tracking_uri(f"sqlite:///{(CARPETA / 'mlflow.db').as_posix()}")
    cliente = mlflow.MlflowClient()
    registro = cliente.get_model_version(NOMBRE_REGISTRO, str(version))
    corrida = cliente.get_run(registro.run_id)

    destino = CARPETA / "modelo"
    with tempfile.TemporaryDirectory() as temporal:
        descargado = Path(mlflow.artifacts.download_artifacts(f"models:/{NOMBRE_REGISTRO}/{version}", dst_path=temporal))
        if destino.exists():
            shutil.rmtree(destino)
        destino.mkdir()
        shutil.copy2(descargado / "model.pkl", destino / "modelo.pkl")
        # La copia de preparacion.py que se guardó con esta versión (la necesita el modelo para cargarse)
        shutil.copy2(descargado / "code" / "preparacion.py", destino / "preparacion.py")

    metricas = {k.replace("holdout_", ""): round(v, 4) for k, v in corrida.data.metrics.items()
                if k.startswith("holdout_")}
    metadatos = {
        "nombre": NOMBRE_REGISTRO,
        "version": int(registro.version),
        "corrida_mlflow": registro.run_id,
        "fecha_registro": datetime.fromtimestamp(registro.creation_timestamp / 1000).isoformat(timespec="seconds"),
        "fecha_exportacion": datetime.now().isoformat(timespec="seconds"),
        "modelo": corrida.data.params.get("modelo"),
        "umbral": float(corrida.data.params["umbral"]),
        "clases": {"0": "Cumplidor", "1": "Moroso"},
        "columnas": COLUMNAS,
        "valores_iniciales": valores_iniciales(),
        "metricas_holdout": metricas,
    }
    (destino / "metadata.json").write_text(json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exportado {NOMBRE_REGISTRO} versión {version} a {destino.name}/ (umbral {metadatos['umbral']:.2f})")


if __name__ == "__main__":
    exportar(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
