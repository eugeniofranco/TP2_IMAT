"""Bitácora de predicciones: una fila por predicción."""
import json
import os
import uuid
from datetime import datetime

import pandas as pd

CAMPOS_RESUMEN = ["LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "PAY_AMT1"]


def contar_fuera_de_rango(casos, rangos):
    """Cuántas variables de cada fila caen fuera del rango visto en entrenamiento."""
    fuera = pd.Series(0, index=casos.index)
    for col, (minimo, maximo) in rangos.items():
        if col in casos:
            fuera += ((casos[col] < minimo) | (casos[col] > maximo)).astype(int)
    return fuera


def registrar(ruta, version, modo, casos, probabilidad, clase, tiempo_ms_total, rangos):
    """Agrega una fila por caso. En modo lote, tiempo_ms es el tiempo del lote prorrateado por caso."""
    n = len(casos)
    filas = pd.DataFrame({
        "fecha_hora": datetime.now().isoformat(timespec="seconds"),
        "version_modelo": version,
        "modo": modo,
        "id_lote": uuid.uuid4().hex[:8],
        "id_cliente": casos["ID"].values if "ID" in casos else range(n),
        "resumen_entrada": [json.dumps({c: float(fila[c]) for c in CAMPOS_RESUMEN if c in fila})
                            for _, fila in casos.iterrows()],
        "n_faltantes": casos.isna().sum(axis=1).values,
        "n_fuera_de_rango": contar_fuera_de_rango(casos, rangos).values,
        "probabilidad": probabilidad,
        "clase": clase,
        "tiempo_ms": tiempo_ms_total / max(n, 1),
    })
    filas.to_csv(ruta, mode="a", header=not os.path.exists(ruta), index=False)
