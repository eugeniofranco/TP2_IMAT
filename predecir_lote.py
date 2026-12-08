"""Despliegue por lotes: lee un CSV de clientes y escribe probabilidad, clase y orden de contacto.

Uso:
    python predecir_lote.py --entrada clientes.csv --salida predicciones.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd

from bitacora import registrar

BASE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--modelo", default=str(BASE / "modelo"))
    ap.add_argument("--config", default=str(BASE / "config_modelo.json"))
    ap.add_argument("--bitacora", default=str(BASE / "bitacora" / "bitacora_lotes.csv"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    modelo = mlflow.sklearn.load_model(args.modelo)
    clientes = pd.read_csv(args.entrada)
    if "ID" not in clientes:    # el ID es opcional: si falta, se numera a los clientes
        clientes.insert(0, "ID", np.arange(1, len(clientes) + 1))

    faltan = sorted(set(cfg["columnas_entrada"]) - set(clientes.columns))
    if faltan:
        sys.exit(f"Faltan columnas en el archivo: {faltan}")

    inicio = time.perf_counter()
    probabilidad = modelo.predict_proba(clientes[cfg["columnas_entrada"]])[:, 1]
    tiempo_ms = (time.perf_counter() - inicio) * 1000
    clase = (probabilidad >= cfg["umbral"]).astype(int)

    salida = pd.DataFrame({
        "ID": clientes["ID"],
        "probabilidad_moroso": probabilidad.round(4),
        "clase": np.where(clase == 1, "Moroso", "Cumplidor"),
        "version_modelo": cfg["version_modelo"],
    })
    salida["orden_contacto"] = (salida["probabilidad_moroso"].where(clase == 1)
                                .rank(ascending=False, method="first"))
    salida.to_csv(args.salida, index=False)

    Path(args.bitacora).parent.mkdir(parents=True, exist_ok=True)
    registrar(args.bitacora, cfg["version_modelo"], "lote", clientes, probabilidad, clase,
              tiempo_ms, cfg["rangos_entrenamiento"])
    print(f"{len(clientes):,} clientes | {clase.sum():,} marcados como morosos | "
          f"{tiempo_ms:.0f} ms de inferencia | salida: {args.salida}")


if __name__ == "__main__":
    main()
