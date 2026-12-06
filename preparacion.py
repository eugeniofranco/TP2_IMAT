"""Preparación de los datos. Se usa igual en el entrenamiento y en producción."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PAGOS_ESTADO = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
SALDOS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAGOS_MONTO = [f"PAY_AMT{i}" for i in range(1, 7)]
DEMOGRAFICAS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
COLUMNAS_BASE = ["LIMIT_BAL"] + PAGOS_ESTADO + SALDOS + PAGOS_MONTO
VARIABLES_NUEVAS = ["atrasos_previos", "max_atraso_previo", "uso_limite", "uso_limite_promedio",
                    "cambio_saldo", "prop_pagada_sep", "prop_pagada_promedio",
                    "meses_sin_pagar", "sin_movimientos"]


def limpiar_datos(df):
    """Reúne los códigos desconocidos o sin documentar, sin mezclarlos con "otros"."""
    df = df.copy()
    if "EDUCATION" in df:
        # 1 = posgrado, 2 = universidad, 3 = secundaria, 4 = otros, 5 = desconocido
        df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]), 5)
    if "MARRIAGE" in df:
        # 1 = casado/a, 2 = soltero/a, 3 = otros, 0 = desconocido
        df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]), 0)
    return df


def crear_variables(df):
    """Resume el historial de cada cliente. Cada fila usa solo sus propios datos."""
    df = df.copy()
    limite = df["LIMIT_BAL"]

    # Septiembre queda afuera porque su código 1 no es comparable con el de los otros meses
    previos = df[PAGOS_ESTADO[1:]]
    df["atrasos_previos"] = previos.ge(1).sum(axis=1)
    df["max_atraso_previo"] = previos.max(axis=1).clip(lower=0)

    df["uso_limite"] = df["BILL_AMT1"] / limite
    df["uso_limite_promedio"] = df[SALDOS].mean(axis=1) / limite
    df["cambio_saldo"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / limite

    # Cada pago se compara con el resumen del mes anterior. Sin saldo, la proporción queda vacía
    resumen = df[SALDOS[1:]].to_numpy(dtype=float)
    pago = df[PAGOS_MONTO[:5]].to_numpy(dtype=float)
    con_saldo = resumen > 0
    proporcion = np.full(resumen.shape, np.nan)
    np.divide(pago, resumen, out=proporcion, where=con_saldo)
    proporcion = pd.DataFrame(np.clip(proporcion, 0, 1), index=df.index)
    df["prop_pagada_sep"] = proporcion[0]
    df["prop_pagada_promedio"] = proporcion.mean(axis=1)
    df["meses_sin_pagar"] = (con_saldo & (pago == 0)).sum(axis=1)

    df["sin_movimientos"] = df[SALDOS + PAGOS_MONTO].eq(0).all(axis=1).astype(int)
    return df


def log_con_signo(x):
    """Logaritmo que conserva el signo, porque hay saldos negativos."""
    return np.sign(x) * np.log1p(np.abs(x))


class PreparadorDatos(TransformerMixin, BaseEstimator):
    """Elige las columnas, limpia los datos y crea variables. Ignora ID y el objetivo."""

    def __init__(self, columnas, limpiar=True, nuevas=True, agrupar_pagos=True):
        self.columnas = columnas
        self.limpiar = limpiar
        self.nuevas = nuevas
        self.agrupar_pagos = agrupar_pagos

    def fit(self, X, y=None):
        self.columnas_salida_ = list(self._preparar(X).columns)
        return self

    def transform(self, X):
        return self._preparar(X)[self.columnas_salida_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columnas_salida_, dtype=object)

    def _preparar(self, X):
        faltan = [c for c in self.columnas if c not in X.columns]
        if faltan:
            raise ValueError(f"Faltan columnas: {faltan}")
        df = X[list(self.columnas)].copy()
        if self.limpiar:
            df = limpiar_datos(df)
        if self.nuevas:
            df = crear_variables(df)
        if self.agrupar_pagos:
            df[PAGOS_ESTADO] = df[PAGOS_ESTADO].clip(upper=3)    # 3 = tres o más meses
        return df


def construir_pipeline(limpiar=True, pagos_categoricos=True, logaritmo=True,
                       nuevas=True, demograficas=True):
    """Arma el pipeline. Lo que se aprende de los datos se ajusta al llamar a fit."""
    columnas = COLUMNAS_BASE + (DEMOGRAFICAS if demograficas else [])
    categoricas = ["SEX", "EDUCATION", "MARRIAGE"] if demograficas and limpiar else []
    categoricas += PAGOS_ESTADO if pagos_categoricos else []
    montos = ["LIMIT_BAL"] + SALDOS + PAGOS_MONTO if logaritmo else []
    numericas = [c for c in columnas + (VARIABLES_NUEVAS if nuevas else [])
                 if c not in categoricas + montos]

    bloques = []
    if numericas:
        bloques.append(("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
            ("escalar", StandardScaler())]), numericas))
    if montos:
        bloques.append(("montos", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("logaritmo", FunctionTransformer(log_con_signo, feature_names_out="one-to-one")),
            ("escalar", StandardScaler())]), montos))
    if categoricas:
        bloques.append(("categoricas", OneHotEncoder(
            min_frequency=30, handle_unknown="infrequent_if_exist", sparse_output=False), categoricas))

    pipeline = Pipeline([
        ("preparar", PreparadorDatos(columnas, limpiar, nuevas, agrupar_pagos=pagos_categoricos)),
        ("transformar", ColumnTransformer(bloques, verbose_feature_names_out=False)),
    ])
    return pipeline.set_output(transform="pandas")
