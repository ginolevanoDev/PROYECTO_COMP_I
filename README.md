# PROYECTO COMP I — Aruba Energía

## Estado actual del proyecto

El proyecto prepara e integra datos meteorológicos de Aruba y utiliza modelos de Machine Learning para anticipar la potencia eólica estimada del parque con 15 minutos de antelación.

Se han implementado y entrenado tres modelos: MLP, Gradient Boosting
y LSTM. Se evalúan frente a una referencia de persistencia.

La potencia utilizada es una estimación basada en datos meteorológicos
y curvas de aerogeneradores; no corresponde a producción eléctrica medida.

## 1. Trabajo realizado

### Ingesta y limpieza de datos

- Carga de datos de 12 estaciones meteorológicas.
- Procesamiento de 421.584 lecturas originales.
- Asociación de las lecturas con sus respectivas estaciones.
- Eliminación de 107.136 registros duplicados.
- Obtención de 314.448 registros depurados.
- Corrección de tipos de datos y normalización temporal.
- Identificación y tratamiento de valores fuera de rango y anomalías.
- Análisis de valores nulos y variables poco fiables.

### Integración meteorológica

Se utiliza ERA5 como fuente meteorológica adicional para enriquecer los datos de las estaciones.

- Incorporación de componentes del viento, temperatura y presión.
- Identificación del punto ERA5 más cercano a las estaciones.
- Selección del punto ERA5 situado en las coordenadas (12.5, -70.0).
- Interpolación de los datos horarios a intervalos de 5 minutos.
- Comprobación de la frecuencia temporal.
- Validación de correspondencia temporal y ausencia de duplicados tras la integración.

### Estimación de potencia eólica

Se han implementado funciones para estimar la generación del parque eólico a partir de los datos meteorológicos y de los parámetros de los aerogeneradores.

Las principales variables derivadas son:

- `ws_buje_ms`: velocidad del viento a altura de buje.
- `rho`: densidad del aire.
- `park_kw_curva`: potencia estimada utilizando la curva de los aerogeneradores.
- `park_kw`: potencia estimada calibrada del parque.
- `kw_por_turbina`: potencia estimada por aerogenerador.

La potencia calculada se encuentra entre 0 y 22.783,05 kW, dentro del límite de 30.000 kW establecido para el parque.

**Nota:** la potencia es una estimación basada en ERA5 y la curva de potencia. No representa una medición directa de producción eléctrica real.

### Demanda eléctrica

El pipeline contempla la integración de demanda eléctrica.

Cuando no existe una serie real disponible, se utiliza un perfil sintético parametrizado en `config/config.yaml`.

La demanda sintética se identifica mediante la variable `demanda_sintetica` y no debe confundirse con demanda eléctrica observada.

## 2. Pipeline ETL

El proyecto dispone de un comando para ejecutar el proceso completo de ingesta, limpieza e integración.

### Requisitos

- Python 3.13.7: versión comprobada en macOS.
- Dependencias con versiones exactas en `requirements-lock.txt`.
- Archivos originales disponibles en las rutas configuradas.

### Instalación

Desde la raíz del repositorio:

```bash
python3.13 -m venv .venv313
source .venv313/bin/activate
python -m pip install -r requirements-lock.txt
```

En Windows debe utilizarse el comando de activación correspondiente al entorno virtual.

### Ejecución completa

```bash
python scripts/run_pipeline.py
```

Este comando ejecuta:

1. `scripts/run_etl.py`: carga y limpieza de estaciones y lecturas.
2. `scripts/run_integracion_5min.py`: integración meteorológica y estimación de potencia.
3. `scripts/run_features.py`: creación de variables predictoras, objetivos futuros y dataset de modelado.

Los resultados se guardan en:
```text
data/interim/clean.parquet
data/processed/dataset_5min.parquet
data/processed/dataset_modelado.parquet
```

## 3. Dataset final

El dataset integrado generado contiene:

| Característica | Resultado |
|---|---|
| Registros | 314.448 |
| Estaciones | 12 |
| Frecuencia temporal | 5 minutos |
| Duplicados estación-fecha | 0 |
| Intervalos irregulares | 0 |
| Nulos en viento ERA5 y potencia | 0 |
| Potencia eólica estimada | 0–22.783,05 kW |

Se han conservado las lecturas meteorológicas y añadido variables relacionadas con ERA5, potencia eólica, demanda y tiempo.

El archivo resultante es:

`data/processed/dataset_5min.parquet`

## 4. Preparación para Machine Learning

A partir del dataset integrado se construye una serie con una fila
por instante, con frecuencia de 5 minutos.

Se generan variables de valores anteriores (lags), estadísticas de
ventanas temporales y variables de calendario. El objetivo principal
es predecir la potencia estimada 15 minutos después (`y_t15`).

El archivo `data/processed/dataset_modelado.parquet` contiene
26.185 filas y 55 variables predictoras, además de objetivos y
columnas auxiliares.

La división respeta el orden temporal:

| Conjunto | Instantes |
|---|---:|
| Entrenamiento | 20.947 |
| Prueba | 5.238 |

Se excluyen tres filas entre ambos conjuntos como separación temporal
de 15 minutos. La información de la división se guarda en
`reports/metrics/split.json`.

El ajuste de hiperparámetros utiliza validación temporal dentro del
periodo de entrenamiento. El conjunto de test se reserva para la
evaluación final.

## 5. EDA

El análisis exploratorio se encuentra en:

`notebooks/EDA_Aruba_Energia.ipynb`

Se han estudiado las dimensiones, tipos de datos, distribuciones, valores nulos, duplicados, valores anómalos y relaciones entre variables meteorológicas.

También se ha documentado la calidad de los datos, las limitaciones de algunas mediciones y la utilidad de fuentes meteorológicas externas.

## 6. Pruebas

El proyecto utiliza pytest para verificar las funcionalidades implementadas.

Para ejecutar las pruebas:

```bash
python -m pytest tests/ -v
```

**Última ejecución comprobada: 132 pruebas superadas, sin fallos ni omisiones, en macOS con Python 3.13.7.**

Las pruebas cubren la ingesta, limpieza, integración de fuentes, validaciones meteorológicas y cálculos de potencia.

## 7. Configuración

Los principales parámetros se encuentran en:

`config/config.yaml`

El archivo permite configurar las rutas, frecuencia temporal, umbrales de limpieza, parámetros meteorológicos, demanda y factor de calibración.

Los parámetros de las turbinas se mantienen en:

`config/turbinas.yaml`

## 8. GitHub y Git LFS

El repositorio se encuentra en:

https://github.com/ginolevanoDev/PROYECTO_COMP_I

Para clonar el proyecto:

```bash
git clone https://github.com/ginolevanoDev/PROYECTO_COMP_I.git
cd PROYECTO_COMP_I
git lfs install
git lfs pull
```

Git LFS se utiliza para gestionar archivos grandes configurados en `.gitattributes`.

Los archivos de entrada necesarios para ejecutar el pipeline deben estar disponibles en las rutas definidas en `config/config.yaml`.

No se deben subir entornos virtuales, credenciales ni archivos temporales.

Antes de compartir cambios:

```bash
git status
```

Los cambios deben integrarse mediante el flujo de ramas y Pull Requests establecido por el equipo.

## 9. Verificación pendiente de la entrega de modelos

- Completar la comparación conjunta y justificar la selección del modelo.
- Consolidar el informe de esta entrega.
- Completar los ejemplos de carga y predicción de los modelos exportados.
- Comprobar la ejecución completa en un entorno limpio.
- Repetir los entrenamientos y comparar sus métricas.
- Registrar los tiempos de ejecución y el consumo de memoria.

## Aplicación Streamlit (HU-40)

Se ha desarrollado una interfaz web inicial para el sistema de predicción energética de Aruba.

### Ejecución

Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

Iniciar la aplicación:

```bash
python -m streamlit run app.py
```

La aplicación se abrirá en el navegador, normalmente en http://localhost:8501.

### Modelo predictivo

Por defecto, la aplicación intenta cargar `modelo_aruba_energia.pkl`.

Si el archivo no existe, está vacío o no puede cargarse, se muestra un mensaje de error o aviso sin detener la aplicación.

### Modo de prueba

Mientras el modelo definitivo no esté disponible, se puede generar un modelo provisional con:

```bash
python scripts/crear_modelo_prueba.py
```

Este comando crea el archivo `modelo_prueba.pkl`, que está excluido de GitHub mediante `.gitignore`.

Para utilizarlo, activar la casilla "Usar modelo provisional de prueba" en la aplicación.

El modelo provisional siempre predice 1000 kW y se utiliza únicamente para comprobar el funcionamiento de la interfaz. No representa una predicción energética real.



## Formulario de entrada manual (HU-41)

Se ha desarrollado un formulario en la aplicación Streamlit
para introducir datos meteorológicos manualmente.

### Campos disponibles

- Velocidad del viento (km/h).
- Temperatura (°C).
- Humedad relativa (%).

Cada campo incluye unidades, valores permitidos y texto de ayuda.

### Funcionamiento

El botón "Predecir" envía los datos al modelo disponible.

En modo de prueba, el formulario utiliza un modelo provisional
que recibe las tres variables y devuelve siempre 1000 kW.

Si no hay ningún modelo disponible, la aplicación muestra
un aviso y no intenta realizar la predicción.

### Limitaciones actuales

El formulario utiliza tres variables provisionales.

Para integrar uno de los modelos entrenados en la aplicación,
será necesario adaptar los campos y su orden a las variables
de entrada del modelo seleccionado.

Las predicciones del modo de prueba no son reales.

## Sprint 3 - HU-31 y HU-42

Durante el Sprint 3 se ha desarrollado un modelo de referencia de persistencia y se ha ampliado la aplicación Streamlit para visualizar el balance energético previsto a 15 minutos.

### HU-31 - Modelo de referencia de persistencia

Se ha implementado un modelo de persistencia que utiliza la potencia eólica actual como predicción para los siguientes 15 minutos.

**Fórmula utilizada:**

`potencia_predicha(t+15) = potencia_actual(t)`

**Funcionalidades implementadas:**

- Lectura del dataset energético `data/processed/dataset_5min.parquet`.
- Eliminación de potencias duplicadas por instante temporal, debido a la existencia de 12 estaciones meteorológicas.
- Generación de predicciones para un horizonte de 15 minutos.
- Comparación entre la potencia predicha y la potencia correspondiente al instante futuro.
- División cronológica de los datos en entrenamiento y evaluación, reutilizando `dividir_train_test()`.
- Cálculo de las métricas RMSE y R² sobre el conjunto de evaluación.
- Almacenamiento de los resultados en un archivo JSON.

**Resultados obtenidos:**

| Métrica | Resultado |
|---|---|
| RMSE | 275,04 kW |
| R² | 0,99199 |
| Predicciones evaluadas | 5.238 |

**Archivos desarrollados:**

- `src/models/persistence.py`: funciones del modelo de persistencia.
- `scripts/run_persistencia.py`: ejecución de la evaluación y guardado de resultados.
- `tests/funcionales/test_rf10_persistencia.py`: pruebas automáticas.
- `reports/persistencia_hu31.json`: métricas de referencia.

**Ejecución:**

`python scripts/run_persistencia.py`

**Pruebas realizadas:**

- 3 pruebas automáticas superadas.
- Comprobación de la eliminación de registros duplicados.
- Comprobación de las predicciones a 15 minutos.
- Comprobación de la detección de potencias inconsistentes.

**Limitaciones:**

- La potencia del parque eólico es estimada a partir de datos ERA5 y no corresponde a mediciones reales de generación.
- El modelo de persistencia sirve como referencia para comparar los futuros modelos de Machine Learning.
- El buen resultado obtenido debe interpretarse teniendo en cuenta que los datos meteorológicos se han interpolado temporalmente.

### HU-42 - Visualización de predicción, demanda y déficit energético

Se ha ampliado la aplicación web Streamlit para mostrar el balance energético previsto a 15 minutos.

**Funcionalidades implementadas:**

- Incorporación de un campo para introducir manualmente la demanda esperada en kW.
- Visualización de la potencia eólica prevista.
- Visualización de la demanda esperada.
- Cálculo de la demanda no cubierta por generación eólica.
- Presentación de los tres resultados mediante `st.metric()`.
- Formato numérico español con separadores de miles y comas decimales.
- Separación del cálculo del balance en una función independiente para facilitar las pruebas.

**Fórmula utilizada:**

`deficit_kw = demanda_esperada_kw - potencia_prevista_kw`

Un resultado positivo indica demanda no cubierta por generación eólica. Un resultado negativo indica excedente eólico.

**Archivos desarrollados o modificados:**

- `app.py`: ampliación del formulario y visualización del balance energético.
- `src/app/balance.py`: función `calcular_deficit()`.
- `tests/funcionales/test_rf17_balance.py`: pruebas automáticas del cálculo.

**Ejecución:**

`python -m streamlit run app.py`

Para utilizar el modo provisional, se debe generar previamente el modelo de prueba mediante `python scripts/crear_modelo_prueba.py`, si todavía no existe.

**Pruebas realizadas:**

- 4 pruebas automáticas superadas.
- Comprobación del déficit positivo.
- Comprobación del balance igual a cero.
- Comprobación del excedente eólico.
- Comprobación de operaciones con valores decimales.
- Pruebas manuales en la aplicación Streamlit.
- Comprobación de que los indicadores se actualizan al modificar la demanda esperada.

**Ejemplo de funcionamiento provisional:**

| Indicador | Valor |
|---|---|
| Potencia prevista | 1.000,00 kW |
| Demanda esperada | 150.000,00 kW |
| Demanda no cubierta por eólica | 149.000,00 kW |

**Prueba de rendimiento provisional:**

Se ha medido el tiempo de cálculo de una predicción con el modelo provisional y del balance energético.

- Tiempo obtenido: 0,005352 segundos.
- Tiempo máximo requerido: 2 segundos.
- Resultado de esta comprobación provisional: satisfactorio.

**Limitaciones:**

- El modelo provisional devuelve siempre una potencia de 1.000 kW.
- La demanda esperada se introduce manualmente.
- El valor inicial de 121.000 kW corresponde a la demanda media sintética configurada en el proyecto.
- La demanda no cubierta por eólica no representa el déficit eléctrico total de Aruba, ya que no incluye otras fuentes de generación.
- Está pendiente integrar el modelo predictivo definitivo y sus variables de entrada.
- El requisito de respuesta máxima de 2 segundos deberá comprobarse de nuevo con el modelo definitivo y el funcionamiento completo de la aplicación.

### Validación histórica de HU-31 y HU-42

Se ha ejecutado la batería completa de pruebas del proyecto mediante:

`python -m pytest -v`

**Resultado:** 64 pruebas superadas, 0 fallidas y 8 advertencias existentes de Pandas.

Las HU-31 y HU-42 incorporan un total de 7 pruebas automáticas nuevas.

Las funcionalidades de referencia y visualización provisional están implementadas y probadas. La integración con el modelo definitivo queda pendiente del desarrollo del equipo de Machine Learning.



### HU-70 - Modelo predictivo LSTM con PyTorch

Se ha implementado un tercer modelo de Machine Learning basado en una red neuronal recurrente LSTM (*Long Short-Term Memory*) utilizando PyTorch. Su objetivo es predecir la potencia eólica del parque de Aruba con un horizonte de 15 minutos, empleando información meteorológica, temporal y de potencia de los instantes anteriores.

**Funcionalidades implementadas:**

- Implementación de una arquitectura LSTM en PyTorch, compatible con ejecución en CPU.
- Preparación de secuencias temporales a partir del dataset procesado con frecuencia de 5 minutos.
- Predicción de la potencia eólica (`park_kw`) con un horizonte de 15 minutos.
- Normalización de variables mediante `StandardScaler`, ajustado exclusivamente con los datos de entrenamiento.
- División temporal de los datos en entrenamiento, validación y test, respetando la separación cronológica.
- Búsqueda y comparación de hiperparámetros utilizando únicamente el conjunto de validación.
- Entrenamiento con optimizador Adam, función de pérdida MSE y *early stopping*.
- Evaluación mediante MAE, RMSE y R².
- Comparación con el modelo de referencia de persistencia.
- Exportación del modelo entrenado en formato `.pkl`.
- Generación de seis gráficos para analizar el entrenamiento y las predicciones.

**Arquitectura seleccionada:**

Se realizaron ocho experimentos iniciales con distintas combinaciones de ventanas temporales, unidades LSTM, número de capas y tasas de aprendizaje. Posteriormente, se ampliaron los entrenamientos de los dos mejores candidatos.

La arquitectura definitiva se seleccionó por su rendimiento en validación:

| Hiperparámetro | Valor |
|---|---|
| Arquitectura | LSTM |
| Framework | PyTorch |
| Ventana temporal | 12 registros (60 minutos) |
| Variables de entrada | 6 |
| Unidades LSTM | 32 |
| Capas LSTM | 1 |
| Learning rate | 0.001 |
| Batch size | 128 |
| Optimizador | Adam |
| Función de pérdida | MSE |
| Épocas máximas | 100 |
| Paciencia de early stopping | 10 |
| Mejor época | 75 |
| Épocas ejecutadas | 85 |
| Horizonte de predicción | 15 minutos |

Las variables de entrada son `park_kw`, `ws100_ms`, `u100`, `v100`, `hora_sin` y `hora_cos`.

**Preparación de datos:**

Se utiliza el archivo `data/processed/dataset_5min.parquet`, eliminando los registros duplicados por instante temporal para construir una única serie cronológica.

La división sigue las fechas oficiales definidas en `reports/metrics/split.json`.

Dentro del periodo de entrenamiento se reserva una parte final para validación temporal. El conjunto de test se mantiene separado y no participa en la selección de los hiperparámetros ni de la mejor época.

**Resultados obtenidos:**

La evaluación final produjo los siguientes resultados:

| Métrica | Ajuste | Validación | Test |
|---|---:|---:|---:|
| MAE (kW) | 66.89 | 96.12 | 101.21 |
| RMSE (kW) | 109.55 | 144.75 | 156.41 |
| R² | 0.9997 | 0.9986 | 0.9974 |

**Comparación con persistencia en test:**

| Métrica | LSTM | Persistencia |
|---|---:|---:|
| MAE (kW) | 101.21 | 197.05 |
| RMSE (kW) | 156.41 | 275.04 |
| R² | 0.9974 | 0.9920 |

La LSTM consiguió una reducción del **43.13 % en RMSE** respecto al modelo de persistencia sobre el conjunto de test.

Las predicciones muestran una elevada correspondencia con los valores de referencia, aunque se observan errores mayores durante determinadas variaciones rápidas de potencia.

La variable `park_kw` procede del dataset procesado del proyecto y representa potencia estimada. Por tanto, las métricas obtenidas no deben interpretarse como una validación sobre mediciones reales de producción.

**Gráficos generados:**

Se han generado seis gráficos en `reports/figures/lstm/`:

1. `01_curvas_aprendizaje.png`: evolución del MSE de entrenamiento y validación.
2. `02_serie_temporal_test.png`: comparación temporal entre referencia, LSTM y persistencia.
3. `03_real_vs_predicho.png`: valores reales frente a predichos.
4. `04_residuos.png`: análisis de los errores de predicción.
5. `05_distribucion_errores.png`: distribución de los residuos de LSTM y persistencia.
6. `06_comparacion_metricas.png`: comparación de MAE y RMSE en test.

**Archivos desarrollados o modificados:**

- `src/models/lstm.py`: arquitectura, preparación de secuencias, normalización, entrenamiento y predicción.
- `scripts/probar_lstm.py`: experimento inicial.
- `scripts/buscar_hiperparametros_lstm.py`: búsqueda de ocho configuraciones.
- `scripts/afinar_finalistas_lstm.py`: comparación ampliada de los dos finalistas.
- `scripts/evaluar_lstm_final.py`: entrenamiento seleccionado, evaluación y exportación del modelo.
- `scripts/graficos_lstm.py`: generación de los seis gráficos.
- `models/lstm_final.pkl`: modelo entrenado y serializado.
- `reports/metrics/lstm_final.json`: métricas e historial del modelo final.
- `reports/metrics/lstm_busqueda.csv`: resultados de la búsqueda inicial.
- `reports/metrics/lstm_finalistas.csv`: resultados de los finalistas.
- `reports/predictions/lstm_test_predictions.csv`: predicciones del conjunto de test.
- `requirements.txt`: incorporación de PyTorch.

**Ejecución:**

Para reproducir los experimentos, partiendo del dataset procesado y de las dependencias instaladas:

1. Búsqueda inicial: `python scripts/buscar_hiperparametros_lstm.py`
2. Ajuste de finalistas: `python scripts/afinar_finalistas_lstm.py`
3. Evaluación del modelo seleccionado: `python scripts/evaluar_lstm_final.py`
4. Generación de gráficos: `python scripts/graficos_lstm.py`

La ejecución se ha realizado utilizando PyTorch en CPU.

El modelo exportado se ha cargado satisfactoriamente desde un proceso independiente de Python y se ha comprobado que permite realizar inferencias sin repetir el entrenamiento. Para cargar el archivo `.pkl` se necesita disponer del módulo `src.models.lstm` y de las dependencias compatibles.

**Estado de la HU-70:**

La implementación, búsqueda de hiperparámetros, evaluación, generación de gráficos y exportación del modelo están realizadas. La integración con los demás modelos predictivos y la aplicación principal es una tarea independiente que debe coordinarse con el equipo.


## Entrega 2: Modelos — entorno verificado

### Orden de ejecución

Después de instalar las dependencias y descargar los datos:

1. Ejecutar `python scripts/run_pipeline.py`.
2. Ejecutar todas las celdas de `notebooks/modelo_1_mlp.ipynb`.
3. Ejecutar todas las celdas de `notebooks/modelo_2_gbm.ipynb`.
4. Entrenar la LSTM con `python scripts/evaluar_lstm_final.py`.
5. Generar sus gráficos con `python scripts/graficos_lstm.py`.
6. Ejecutar todas las celdas de `notebooks/modelo_3_lstm.ipynb`.
7. Ejecutar el notebook comparativo de HU-36 cuando esté disponible.

Los notebooks deben utilizar el entorno donde se instalaron
las dependencias. Los entrenamientos pueden sobrescribir
modelos y resultados.

### Modelos exportados

| Archivo | Modelo | Entrada | Objetivo |
|---|---|---|---|
| `models/modelo_1_mlp.pkl` | MLP | 55 variables | Potencia estimada a 15 minutos |
| `models/modelo_2_gbm.pkl` | Gradient Boosting | 55 variables | Potencia estimada a 15 minutos |
| `models/lstm_final.pkl` | LSTM | 12 registros con 6 variables | Potencia estimada a 15 minutos |

### Ejemplo de carga y predicción

Desde la raíz del repositorio:

```python
import pandas as pd
from src.models.export import predecir

datos = pd.read_parquet("data/processed/dataset_modelado.parquet")
ejemplo = datos.loc[datos["split"] == "test"].head(5)

for nombre in ["modelo_1_mlp", "modelo_2_gbm"]:
    print(nombre, predecir(f"models/{nombre}.pkl", ejemplo))
```

La LSTM requiere PyTorch y el módulo `src.models.lstm`.
Su formato de carga es diferente: el ejemplo completo y ejecutado
está en `notebooks/modelo_3_lstm.ipynb`.

Las instrucciones detalladas y las verificaciones realizadas
están en [Exportación y uso](docs/informe/07_exportacion_y_uso.md).
Las evidencias se conservan en `reports/verificacion_hu38/`.

Se han ejecutado las comprobaciones en macOS con Python 3.13.7,
utilizando el entorno virtual .venv313.

Las versiones exactas de las dependencias están recogidas en
requirements-lock.txt.

### Instalación del entorno

    python3.13 -m venv .venv313
    source .venv313/bin/activate
    python -m pip install -r requirements-lock.txt

### Comprobaciones realizadas

Se generó el dataset de modelado mediante:

    python scripts/run_features.py

Después se ejecutaron las pruebas:

    python -m pytest tests/ -q -rs

Resultado: 132 pruebas superadas, sin fallos ni pruebas omitidas.
Se repitieron las pruebas con el mismo resultado.

Esta comprobación verifica las pruebas automatizadas.
La reproducción completa del entrenamiento se verifica por separado.