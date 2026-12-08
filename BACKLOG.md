# Backlog y sprints

Se trabajó con **Scrum**: sprints cortos de alrededor de una semana, cada uno con su backlog de tareas y una revisión del grupo al cierre. Se eligió porque el desarrollo del modelo es iterativo: cada sprint cerró una etapa (datos, modelado, despliegue, monitoreo) y sus resultados se revisaron antes de construir la siguiente. El código y las dependencias (`requirements.txt`) quedaron versionados en este repositorio, los experimentos quedaron registrados en MLflow y el modelo empaquetado con su versión, para que el trabajo sea reproducible; el monitoreo cierra el ciclo con un criterio de reentrenamiento. El tablero se lleva en **GitHub Projects** (vista *Board*: Por hacer / En curso / Hecho), y cada tarea tiene responsable y sprint.

## Sprint 1: Problema y datos (hasta el 24/11) Responsable: Eugenio Franco y Cecilia Raquel Cubas
- [x] Elegir el dataset y validar los requisitos de la consigna (objetivo, tamaño, licencia)
- [x] Redactar contexto, problema y propuesta
- [x] Diagrama de arquitectura de datos
- [x] Controles de calidad y lectura de los códigos sin documentar
- [x] Separar el lote de producción

## Sprint 2: Preparación y modelado (25/11 al 1/12) Responsable: Cecilia Raquel Cubas
- [x] Análisis exploratorio (univariado, bivariado, multivariado)
- [x] `preparacion.py`: limpieza, variables nuevas y pipeline con comprobaciones
- [x] Línea base (regla `PAY_0 ≥ 1`)
- [x] Búsqueda bayesiana de hiperparámetros (Random Forest y Boosting) registrada en MLflow
- [x] Comparación en validación cruzada y aporte de los grupos de variables

## Sprint 3: Selección, despliegue y monitoreo (2/12 al 6/12) Responsable: Sofía Carranza y Eugenio Franco
- [x] Ganancia con la matriz de costos (umbral 0,30)
- [x] Análisis de errores, calibración y atributos protegidos
- [x] Elección definitiva y comprobación en el hold-out con IC
- [x] Paquete MLflow con versión + `config_modelo.json`
- [x] `predecir_lote.py`, `app.py` y bitácora
- [x] Publicar la app en Streamlit Community Cloud (<https://tp2imat-jhvpeddb9d6szvvct645fb.streamlit.app/>)
- [x] Monitoreo: evaluación en línea, desvíos, escenario simulado, criterio de reentrenamiento
- [x] Interpretación: permutación, SHAP y tres casos individuales

## Sprint 4: Entrega y exposición (7/12 al 9/12)
- [x] Informe (hasta 15 páginas). Responsable: Sofía Carranza
- [x] README y requirements finales; subir al repositorio el código, el modelo y la bitácora
- [x] Ensayo de la exposición (mínimo 3 minutos por integrante y máximo 15 minutos por grupo, con la app funcionando)
- [ ] Entrega en el campus: 8/12. Responsable: Sofía Carranza
- [ ] Presentación 9/12. Responsables: Sofía Carranza, Cecilia Raquel Cubas y Eugenio Franco
