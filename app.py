"""App Streamlit: un cliente o un lote, con bitácora."""
import json
import time
from pathlib import Path

import mlflow.sklearn
import pandas as pd
import streamlit as st

from bitacora import registrar

BASE = Path(__file__).resolve().parent
BITACORA = BASE / "bitacora" / "bitacora_app.csv"
BITACORA.parent.mkdir(exist_ok=True)
MESES = ["septiembre", "agosto", "julio", "junio", "mayo", "abril"]
PAGOS_ESTADO = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

st.set_page_config(page_title="Moroso o cumplidor", layout="wide")


@st.cache_resource
def cargar():
    cfg = json.loads((BASE / "config_modelo.json").read_text(encoding="utf-8"))
    return mlflow.sklearn.load_model(str(BASE / "modelo")), cfg


modelo, cfg = cargar()


def predecir(df, modo):
    inicio = time.perf_counter()
    probabilidad = modelo.predict_proba(df[cfg["columnas_entrada"]])[:, 1]
    ms = (time.perf_counter() - inicio) * 1000
    clase = (probabilidad >= cfg["umbral"]).astype(int)
    registrar(BITACORA, cfg["version_modelo"], modo, df, probabilidad, clase, ms, cfg["rangos_entrenamiento"])
    return probabilidad, clase


with st.sidebar:
    st.header("Ficha del modelo")
    st.write(f"**Versión:** {cfg['version_modelo']}")
    st.write(f"**Entrenado:** {cfg['fecha_entrenamiento']}")
    st.write(f"**Algoritmo:** {cfg['algoritmo']}")
    st.write(f"**Umbral:** {cfg['umbral']:.2f}")
    st.subheader("Evaluación offline (hold-out)")
    st.json(cfg["metricas_holdout"])
    if BITACORA.exists():
        st.download_button("Descargar bitácora", BITACORA.read_bytes(), "bitacora_app.csv", "text/csv")

st.title("¿Moroso o cumplidor el mes próximo?")
tab_uno, tab_lote = st.tabs(["Un cliente", "Lote (CSV)"])

with tab_uno:
    defecto = cfg["valores_por_defecto"]
    with st.form("cliente"):
        c1, c2, c3 = st.columns(3)
        d = {"ID": 0}
        with c1:
            st.markdown("**Cliente y crédito**")
            d["LIMIT_BAL"] = st.number_input("Límite de crédito (NT$)", 1000.0, value=float(defecto["LIMIT_BAL"]), step=10000.0)
            d["AGE"] = st.number_input("Edad", 18, 100, int(defecto["AGE"]))
            d["SEX"] = st.selectbox("Sexo", [1, 2], format_func={1: "Hombre", 2: "Mujer"}.get)
            d["EDUCATION"] = st.selectbox("Educación", [1, 2, 3, 4, 5],
                format_func={1: "Posgrado", 2: "Universidad", 3: "Secundaria", 4: "Otros", 5: "Desconocido"}.get)
            d["MARRIAGE"] = st.selectbox("Estado civil", [1, 2, 3],
                format_func={1: "Casado/a", 2: "Soltero/a", 3: "Otros"}.get)
        with c2:
            st.markdown("**Estado de pago** (-2, -1, 0 o meses de atraso)")
            for col, mes in zip(PAGOS_ESTADO, MESES):
                d[col] = st.selectbox(f"{mes.capitalize()}", list(range(-2, 9)), index=2, key=col)
        with c3:
            st.markdown("**Saldos y pagos (NT$)**")
            for i, mes in enumerate(MESES, start=1):
                a, b = st.columns(2)
                d[f"BILL_AMT{i}"] = a.number_input(f"Saldo {mes}", value=float(defecto[f"BILL_AMT{i}"]))
                d[f"PAY_AMT{i}"] = b.number_input(f"Pago {mes}", 0.0, value=float(defecto[f"PAY_AMT{i}"]))
        enviar = st.form_submit_button("Predecir")
    if enviar:
        caso = pd.DataFrame([d])
        probabilidad, clase = predecir(caso, "individual")
        st.metric("Probabilidad de ser moroso", f"{probabilidad[0]:.1%}")
        (st.error if clase[0] else st.success)("Moroso: contactar y pausar créditos nuevos" if clase[0] else "Cumplidor")
        st.caption("Datos enviados al modelo")
        st.dataframe(caso)

with tab_lote:
    archivo = st.file_uploader("CSV con las columnas del dataset original (ID opcional)", type="csv")
    if archivo is None:
        st.session_state.pop("lote", None)
    else:
        clave = (archivo.name, archivo.size)
        lote = st.session_state.get("lote")
        # Se predice y se registra en la bitácora una sola vez por archivo (no cada vez que la página se actualiza)
        if lote is None or lote["clave"] != clave:
            clientes = pd.read_csv(archivo)
            if "ID" not in clientes:
                clientes.insert(0, "ID", range(1, len(clientes) + 1))
            faltan = sorted(set(cfg["columnas_entrada"]) - set(clientes.columns))
            if faltan:
                lote = {"clave": clave, "error": f"Faltan columnas: {faltan}"}
            else:
                probabilidad, clase = predecir(clientes, "lote")
                salida = pd.DataFrame({"ID": clientes["ID"],
                                       "probabilidad_moroso": probabilidad.round(4),
                                       "clase": pd.Series(clase).map({1: "Moroso", 0: "Cumplidor"})})
                lote = {"clave": clave, "salida": salida.sort_values("probabilidad_moroso", ascending=False),
                        "morosos": int(clase.sum())}
            st.session_state["lote"] = lote
        if "error" in lote:
            st.error(lote["error"])
        else:
            salida = lote["salida"]
            st.write(f"{len(salida):,} clientes | {lote['morosos']:,} marcados como morosos")
            st.dataframe(salida.head(100))
            st.download_button("Descargar predicciones", salida.to_csv(index=False).encode(),
                               "predicciones.csv", "text/csv")
