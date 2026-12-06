"""App para predecir clientes morosos. Ejecutar con: streamlit run app.py"""
import time

import pandas as pd
import streamlit as st

from servicio import cargar_modelo, controlar, leer_bitacora, predecir, registrar

st.set_page_config(page_title="Predicción de morosos", layout="wide")


@st.cache_resource
def obtener_modelo():
    return cargar_modelo()


modelo, metadatos = obtener_modelo()
UMBRAL = metadatos["umbral"]
INICIAL = metadatos["valores_iniciales"]
COLUMNAS = metadatos["columnas"]

MESES = {"PAY_0": "septiembre", "PAY_2": "agosto", "PAY_3": "julio", "PAY_4": "junio", "PAY_5": "mayo", "PAY_6": "abril"}
NUMEROS_MES = {"septiembre": 1, "agosto": 2, "julio": 3, "junio": 4, "mayo": 5, "abril": 6}
SEXO = {1: "Hombre", 2: "Mujer"}
EDUCACION = {1: "Posgrado", 2: "Universidad", 3: "Secundaria", 4: "Otros", 5: "Desconocido"}
ESTADO_CIVIL = {1: "Casado/a", 2: "Soltero/a", 3: "Otros", 0: "Desconocido"}
ESTADO_PAGO = {-2: "-2 (sin documentar)", -1: "-1 (pagó en término)", 0: "0 (sin documentar)",
               **{n: f"{n} {'mes' if n == 1 else 'meses'} de atraso" for n in range(1, 9)}}


def opcion(etiqueta, opciones, columna):
    lista = list(opciones)
    return st.selectbox(etiqueta, lista, index=lista.index(INICIAL[columna]), format_func=opciones.get)


# ---------------------------------------------------------------- Encabezado
st.title("Predicción de clientes morosos")
st.caption(f"Modelo: {metadatos['modelo']} · versión {metadatos['version']} · se marca como **moroso** "
           f"si la probabilidad es del {UMBRAL:.0%} o más")

with st.sidebar:
    st.header("Modelo")
    st.write(f"**{metadatos['nombre']}**, versión {metadatos['version']}")
    st.write(f"Registrado el {metadatos['fecha_registro'][:10]}")
    st.subheader("Resultado en el hold-out")
    m = metadatos["metricas_holdout"]
    for clave, nombre in [("f1", "F1"), ("recall", "Recall"), ("precision", "Precisión")]:
        st.write(f"{nombre}: **{m[clave]:.3f}** (IC 95 %: {m[clave + '_ic_inf']:.3f} a {m[clave + '_ic_sup']:.3f})")

un_cliente, archivo, bitacora = st.tabs(["Un cliente", "Archivo de clientes", "Bitácora"])

# ---------------------------------------------------------------- Un cliente
with un_cliente:
    with st.form("cliente"):
        st.subheader("Datos del cliente")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            limite = st.number_input("Límite de crédito ($)", min_value=1.0, step=10_000.0,
                                     value=INICIAL["LIMIT_BAL"], format="%.0f")
        with c2:
            sexo = opcion("Sexo", SEXO, "SEX")
        with c3:
            educacion = opcion("Educación", EDUCACION, "EDUCATION")
        with c4:
            estado_civil = opcion("Estado civil", ESTADO_CIVIL, "MARRIAGE")
        with c5:
            edad = st.number_input("Edad", min_value=18, max_value=100, step=1, value=int(INICIAL["AGE"]))

        st.subheader("Estado de pago, saldo y pago de cada mes")
        st.caption("Los códigos -2 y 0 no están documentados. Suelen interpretarse como «sin consumo» "
                   "y «pago mínimo o parcial».")
        valores = {}
        for columna, mes in MESES.items():
            n = NUMEROS_MES[mes]
            e, s, p = st.columns(3)
            with e:
                valores[columna] = opcion(f"Estado de pago en {mes}", ESTADO_PAGO, columna)
            with s:
                valores[f"BILL_AMT{n}"] = st.number_input(f"Saldo de {mes} ($)", step=1_000.0,
                                                          value=INICIAL[f"BILL_AMT{n}"], format="%.0f")
            with p:
                valores[f"PAY_AMT{n}"] = st.number_input(f"Pago de {mes} ($)", min_value=0.0, step=1_000.0,
                                                         value=INICIAL[f"PAY_AMT{n}"], format="%.0f")
        enviado = st.form_submit_button("Predecir", type="primary")

    if enviado:
        cliente = pd.DataFrame([{"ID": "Formulario", "LIMIT_BAL": limite, "SEX": sexo, "EDUCATION": educacion,
                                 "MARRIAGE": estado_civil, "AGE": edad, **valores}])[["ID"] + COLUMNAS]
        inicio = time.perf_counter()
        resultado = predecir(cliente, modelo, metadatos)
        registrar(resultado, cliente, "Un cliente", time.perf_counter() - inicio, metadatos)

        probabilidad = resultado["probabilidad"].iloc[0]
        clase = resultado["clase"].iloc[0]
        r1, r2 = st.columns(2)
        r1.metric("Probabilidad de ser moroso", f"{probabilidad:.1%}")
        r2.metric("Clase", clase)
        if clase == metadatos["clases"]["1"]:
            st.error(f"Supera el umbral de {UMBRAL:.0%}: el banco debería contactarlo y pausar sus créditos nuevos.")
        else:
            st.success(f"No llega al umbral de {UMBRAL:.0%}: no se lo marca como moroso.")

# ---------------------------------------------------------------- Archivo de clientes
with archivo:
    st.write("Subí un CSV con una fila por cliente y las columnas del dataset original "
             "(`ID` es opcional). Si incluye la columna del objetivo, no se usa.")
    subido = st.file_uploader("Archivo CSV", type="csv")

    if subido is not None and st.button("Predecir el archivo", type="primary"):
        datos = pd.read_csv(subido)
        problemas = controlar(datos, COLUMNAS)
        if problemas:
            st.session_state.pop("lote", None)
            for problema in problemas:
                st.error(problema)
        else:
            inicio = time.perf_counter()
            resultado = predecir(datos, modelo, metadatos)
            segundos = time.perf_counter() - inicio
            # Se registra una sola vez, al predecir (no cada vez que la página se actualiza)
            registrar(resultado, datos, f"Archivo: {subido.name}", segundos, metadatos)
            st.session_state["lote"] = {"nombre": subido.name, "resultado": resultado, "segundos": segundos}

    lote = st.session_state.get("lote")
    if lote:
        resultado = lote["resultado"]
        morosos = (resultado["clase"] == metadatos["clases"]["1"]).sum()
        k1, k2, k3 = st.columns(3)
        k1.metric("Clientes", f"{len(resultado):,}".replace(",", "."))
        k2.metric("Marcados como morosos", f"{morosos:,} ({morosos / len(resultado):.1%})".replace(",", "."))
        k3.metric("Tiempo", f"{lote['segundos']:.2f} s")
        st.write("Morosos ordenados para contactar (primero los de mayor probabilidad):")
        st.dataframe(resultado.dropna(subset=["orden_contacto"]).sort_values("orden_contacto"),
                     hide_index=True, width="stretch")
        st.download_button("Descargar todas las predicciones (CSV)", resultado.to_csv(index=False).encode("utf-8"),
                           file_name=f"predicciones_{lote['nombre']}", mime="text/csv")

# ---------------------------------------------------------------- Bitácora
with bitacora:
    registros = leer_bitacora()
    if registros.empty:
        st.info("Todavía no hay predicciones registradas.")
    else:
        st.write(f"{len(registros):,} predicciones registradas. Se muestran las últimas 100.".replace(",", "."))
        st.dataframe(registros.tail(100).iloc[::-1], hide_index=True, width="stretch")
        st.download_button("Descargar la bitácora (CSV)", registros.to_csv(index=False).encode("utf-8"),
                           file_name="bitacora_predicciones.csv", mime="text/csv")
