# Predicción de clientes morosos de tarjetas de crédito

Trabajo Práctico Integrador (2026) de **Implementación de modelos de aprendizaje automático**
(Maestría en Métodos Cuantitativos para la Gestión y Análisis de Datos en Organizaciones, UBA).

Integrantes: Carranza, Sofia · Cubas, Cecilia · Franco, Eugenio.

El modelo estima la probabilidad de que un cliente de tarjeta de crédito no pague el mes siguiente
y lo marca como **moroso** si esa probabilidad es del 30 % o más.

- App publicada: <https://tp2imat-g5rhbmlegtkpzvw8dzjyut.streamlit.app/>
- Datos: [Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
  (Kaggle; originalmente en el [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)).

## Contenido del repositorio

| Archivo o carpeta | Qué es |
|---|---|
| `TPII_Default_Tarjetas.ipynb` | Notebook con todas las etapas: problema, preparación, modelado, despliegue, monitoreo e interpretación |
| `preparacion.py` | Limpieza, atributos nuevos y pipeline de preparación (lo genera el notebook) |
| `modelo/` | Modelo publicado: `modelo.pkl` (pipeline completo), `metadata.json` (versión, umbral, columnas y métricas) y la copia de `preparacion.py` con la que se entrenó |
| `servicio.py` | Carga el modelo, controla los datos, predice y escribe la bitácora |
| `app.py` | App de Streamlit para predecir un cliente o un archivo de clientes |
| `exportar_modelo.py` | Copia una versión del registro de MLflow a `modelo/` |
| `bitacora/bitacora_predicciones.csv` | Bitácora de predicciones (contiene el lote de producción) |
| `data/credit/UCI_Credit_Card.csv` | Datos originales |
| `data/lote_produccion.csv` | Lote de producción (4.500 clientes), sirve para probar la carga de archivos en la app |
| `requirements.txt` | Librerías de la app |
| `requirements-notebook.txt` | Librerías del notebook |

## Instalación

Se usó **Python 3.11.9**. Desde la carpeta del repositorio:

```bash
git clone https://github.com/eugeniofranco/TP2_IMAT.git
cd TP2_IMAT
python -m venv .venv
.venv\Scripts\activate          # en Windows
# source .venv/bin/activate     # en Linux o Mac
```

- Solo la app: `pip install -r requirements.txt`
- Notebook y app: `pip install -r requirements-notebook.txt`

## Cómo ejecutar cada parte

### 1. Notebook

Abrir `TPII_Default_Tarjetas.ipynb` con el entorno de `requirements-notebook.txt` y ejecutar las celdas en orden.

- Lee los datos de `data/credit/UCI_Credit_Card.csv`.
- La Parte 3 hace la búsqueda de hiperparámetros y tarda más de una hora.
- Los experimentos se guardan con MLflow en `mlflow.db` y `mlruns/`, que se crean al ejecutar la Parte 3
  (no se suben al repositorio). Para verlos: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
- La Parte 3 registra el modelo final en MLflow como `TPI-moroso-o-cumplidor`.

### 2. Exportar el modelo

```bash
python exportar_modelo.py 1
```

Copia la versión indicada del registro de MLflow a `modelo/`. Solo hace falta si se vuelve a entrenar:
el repositorio ya incluye la versión 1.

### 3. App

```bash
streamlit run app.py
```

- **Un cliente:** formulario con los datos de un cliente; devuelve la probabilidad y la clase.
- **Archivo de clientes:** carga un CSV con las columnas del dataset original (por ejemplo, `data/lote_produccion.csv`)
  y devuelve los morosos ordenados para contactar.
- **Bitácora:** últimas predicciones registradas.

Cada predicción se registra en `bitacora/bitacora_predicciones.csv` con la fecha y hora, la versión del modelo,
un resumen de los datos, la probabilidad, la clase y el tiempo de ejecución.

### 4. Monitoreo

Las Partes 4 a 6 del notebook cargan el modelo de `modelo/`, pasan el lote de producción por `servicio.py`,
comparan el desempeño con la evaluación offline, calculan el PSI y explican las predicciones con SHAP.

## Publicación de la app

La app se publica en [Streamlit Community Cloud](https://streamlit.io/cloud) desde este repositorio,
con `app.py` como archivo principal y Python 3.11 (en *Advanced settings*). En la app publicada,
la bitácora se reinicia cada vez que la app se reinicia.
