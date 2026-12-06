"""Funciones de la app: cargar el modelo, controlar los datos, predecir y registrar la bitácora."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd

CARPETA = Path(__file__).resolve().parent
CARPETA_MODELO = CARPETA / "modelo"
BITACORA = Path(os.environ.get("BITACORA_TPI", CARPETA / "bitacora" / "bitacora_predicciones.csv"))
PAGOS_MONTO = [f"PAY_AMT{i}" for i in range(1, 7)]
RESUMEN_ENTRADA = ["LIMIT_BAL", "PAY_0", "BILL_AMT1", "PAY_AMT1"]


def cargar_modelo():
    """Devuelve el modelo y sus metadatos (versión, umbral, columnas y valores iniciales)."""
    metadatos = json.loads((CARPETA_MODELO / "metadata.json").read_text(encoding="utf-8"))
    # El modelo necesita la copia de preparacion.py que se guardó con esta versión
    sys.path.insert(0, str(CARPETA_MODELO))
    with open(CARPETA_MODELO / "modelo.pkl", "rb") as archivo:
        modelo = cloudpickle.load(archivo)
    return modelo, metadatos


def controlar(datos, columnas):
    """Controles críticos, los mismos del notebook. Devuelve la lista de problemas (vacía si no hay)."""
    if datos.empty:
        return ["El archivo no tiene clientes."]
    faltan = [c for c in columnas if c not in datos.columns]
    if faltan:
        return [f"Faltan columnas: {', '.join(faltan)}"]
    problemas = []
    no_numericas = [c for c in columnas if not pd.api.types.is_numeric_dtype(datos[c])]
    if no_numericas:
        problemas.append(f"Estas columnas no son numéricas: {', '.join(no_numericas)}")
    vacias = [c for c in columnas if datos[c].isna().any()]
    if vacias:
        problemas.append(f"Hay valores vacíos en: {', '.join(vacias)}")
    if "ID" in datos.columns and not datos["ID"].is_unique:
        problemas.append("Hay clientes repetidos (ID)")
    if not no_numericas:
        if (datos["LIMIT_BAL"] <= 0).any():
            problemas.append("Hay límites de crédito (LIMIT_BAL) menores o iguales a 0")
        if (datos[PAGOS_MONTO] < 0).any().any():
            problemas.append("Hay montos pagados (PAY_AMT) negativos")
    return problemas


def predecir(datos, modelo, metadatos):
    """Probabilidad, clase y orden de contacto (los morosos, de mayor a menor probabilidad)."""
    probabilidad = modelo.predict_proba(datos[metadatos["columnas"]])[:, 1]
    moroso = probabilidad >= metadatos["umbral"]
    resultado = pd.DataFrame({
        "ID": datos["ID"].to_numpy() if "ID" in datos.columns else np.arange(1, len(datos) + 1),
        "probabilidad": probabilidad.round(4),
        "clase": np.where(moroso, metadatos["clases"]["1"], metadatos["clases"]["0"]),
    })
    resultado["orden_contacto"] = (resultado["probabilidad"].where(moroso)
                                   .rank(ascending=False, method="first").astype("Int64"))
    return resultado


def registrar(resultado, datos, origen, segundos, metadatos):
    """Agrega una fila por cliente a la bitácora (CSV)."""
    filas = pd.DataFrame({
        "fecha_hora": datetime.now().isoformat(timespec="seconds"),
        "version_modelo": metadatos["version"],
        "origen": origen,
        "clientes_en_la_solicitud": len(resultado),
        "ID": resultado["ID"].to_numpy(),
        **{c: datos[c].to_numpy() for c in RESUMEN_ENTRADA},
        "probabilidad": resultado["probabilidad"].to_numpy(),
        "clase": resultado["clase"].to_numpy(),
        # En un archivo, el tiempo total se reparte entre sus clientes
        "tiempo_ms": round(1000 * segundos / len(resultado), 3),
    })
    BITACORA.parent.mkdir(parents=True, exist_ok=True)
    filas.to_csv(BITACORA, mode="a", header=not BITACORA.exists(), index=False, encoding="utf-8")
    return filas


def leer_bitacora():
    return pd.read_csv(BITACORA, encoding="utf-8") if BITACORA.exists() else pd.DataFrame()
