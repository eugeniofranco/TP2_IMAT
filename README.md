# Predicción de clientes morosos de tarjetas de crédito

Trabajo Práctico Integrador (2026) de **Implementación de modelos de aprendizaje automático**
(Maestría en Métodos Cuantitativos para la Gestión y Análisis de Datos en Organizaciones, UBA).

Integrantes: Carranza, Sofia · Cubas, Cecilia · Franco, Eugenio.

El modelo (Random Forest) estima la probabilidad de que un cliente de tarjeta de crédito no pague el mes siguiente
y lo marca como **moroso** si esa probabilidad es del 30 % o más.

- App publicada: <https://tp2imat-jhvpeddb9d6szvvct645fb.streamlit.app/>
- Datos: [Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
  (Kaggle; originalmente en el [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)).

## Contenido del repositorio

| Archivo o carpeta | Qué es |
|---|---|
| `TPII-IMPLEMENTACION.ipynb` | Notebook con todas las etapas: problema, preparación, modelado, despliegue, monitoreo e interpretación |
| `preparacion.py` | Limpieza, atributos nuevos y pipeline de preparación |
| `modelo/` | Modelo publicado en formato MLflow (pipeline completo guardado con skops) |
| `config_modelo.json` | Versión, umbral, columnas de entrada, métricas del hold-out y rangos de entrenamiento |
| `predecir_lote.py` | Despliegue por lotes: lee un CSV de clientes y escribe probabilidad, clase y orden de contacto |
| `app.py` | App de Streamlit para predecir un cliente o un archivo de clientes |
| `bitacora.py` | Registra cada predicción en la bitácora |
| `bitacora/bitacora_lotes.csv` | Bitácora del lote de producción |
| `datos_produccion/` | Lote de producción sin etiqueta (`clientes_produccion.csv`) y sus etiquetas reales (`etiquetas_produccion.csv`) |
| `predicciones_produccion.csv` | Predicciones del lote de producción |
| `data/credit/UCI_Credit_Card.csv` | Datos originales |
| `requirements.txt` | Librerías del modelo y la app |
| `requirements-notebook.txt` | Librerías del notebook |

Los archivos `.py`, el modelo, `config_modelo.json`, la bitácora y los datos de producción los genera el notebook.

## Instalación

Se usó **Python 3.13**. Desde una terminal:

```bash
git clone https://github.com/eugeniofranco/TP2_IMAT.git
cd TP2_IMAT
python -m venv .venv
.venv\Scripts\activate          # en Windows
# source .venv/bin/activate     # en Linux o Mac
```

- Solo el modelo y la app: `pip install -r requirements.txt`
- Notebook, modelo y app: `pip install -r requirements-notebook.txt`

## Cómo ejecutar cada parte

### 1. Notebook

Abrir `TPII-IMPLEMENTACION.ipynb` y ejecutar las celdas en orden. Funciona en local o en Google Colab
(en Colab guarda los archivos en la carpeta `TPI_Default_Tarjetas` de Google Drive).

- Lee los datos de `data/credit/UCI_Credit_Card.csv`.
- La búsqueda de hiperparámetros de la Parte 3 es la parte más lenta.
- Los experimentos se guardan con MLflow en `mlflow.db` y `mlruns/` (no se suben al repositorio).
  Para verlos: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

### 2. Predicción por lotes

```bash
python predecir_lote.py --entrada datos_produccion/clientes_produccion.csv --salida predicciones.csv
```

El CSV debe tener las columnas del dataset original (el `ID` es opcional). Cada cliente se registra
en `bitacora/bitacora_lotes.csv`.

### 3. App

```bash
streamlit run app.py
```

- **Un cliente:** formulario con los datos de un cliente; devuelve la probabilidad y la clase.
- **Lote (CSV):** carga un CSV con las columnas del dataset original (por ejemplo,
  `datos_produccion/clientes_produccion.csv`) y devuelve los clientes ordenados por probabilidad.

Cada predicción se registra en `bitacora/bitacora_app.csv` con la fecha y hora, la versión del modelo,
un resumen de la entrada, la probabilidad, la clase y el tiempo de ejecución.

## Publicación de la app

La app se publica en [Streamlit Community Cloud](https://streamlit.io/cloud) desde este repositorio,
con `app.py` como archivo principal y **Python 3.13** (en *Advanced settings*). En la app publicada,
la bitácora se reinicia cada vez que la app se reinicia.
