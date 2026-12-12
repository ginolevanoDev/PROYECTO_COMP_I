# PROYECTO COMP I — Aruba Energía

## Estado actual del proyecto

Se ha desarrollado y ejecutado un pipeline ETL para la preparación de datos meteorológicos y energéticos de Aruba, con el objetivo de obtener un dataset integrado, depurado y preparado para comenzar posteriormente el modelado mediante Machine Learning.

El proceso incluye la ingesta, limpieza, integración con datos meteorológicos ERA5, remuestreo temporal a 5 minutos, estimación de potencia eólica y generación del dataset procesado.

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

- Python 3.11.
- Dependencias especificadas en `requirements.txt`.
- Archivos originales disponibles en las rutas configuradas.

### Instalación

Desde la raíz del repositorio:

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install -r requirements.txt
```

En Windows debe utilizarse el comando de activación correspondiente al entorno virtual.

### Ejecución completa

```bash
python scripts/run_pipeline.py
```

Este comando ejecuta:

1. `scripts/run_etl.py`: carga y limpieza de estaciones y lecturas.
2. `scripts/run_integracion_5min.py`: integración meteorológica, estimación de potencia y generación del dataset final.

Los resultados se guardan en:

```text
data/interim/clean.parquet
data/processed/dataset_5min.parquet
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

Se ha implementado una función de división cronológica en:

`src/models/split.py`

La estrategia utiliza aproximadamente:

- 80 % de las fechas para entrenamiento.
- 20 % de las fechas para prueba.
- Separación temporal para un horizonte de predicción de 15 minutos.
- Conservación de las 12 estaciones en ambos conjuntos.

Resultados de la comprobación:

| Conjunto | Registros |
|---|---:|
| Entrenamiento | 251.520 |
| Prueba | 62.892 |

La función establece la división temporal. La construcción definitiva de la variable objetivo futura y el entrenamiento de modelos quedan para la fase de modelado.

Debe evitarse utilizar variables que calculan directamente `park_kw` como predictores de ese mismo objetivo sin justificarlo, para prevenir una evaluación engañosa.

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

**Última ejecución comprobada: 57 pruebas superadas.**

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

## 9. Próximos pasos

El dataset se encuentra preparado para iniciar la fase posterior de modelado.

Las siguientes tareas previstas son:

- Completar las variables *lag* y las variables objetivo futuras.
- Entrenar modelos de regresión para predicción a 15 minutos.
- Evaluar los modelos mediante RMSE y R².
- Comparar los resultados con un modelo de persistencia.
- Evaluar las limitaciones derivadas del uso de potencia estimada y demanda sintética.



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

Cuando el equipo termine el modelo definitivo de Machine
Learning, será necesario adaptar los campos y su orden
al vector de entrada real del modelo.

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

### Validación general del Sprint 3

Se ha ejecutado la batería completa de pruebas del proyecto mediante:

`python -m pytest -v`

**Resultado:** 64 pruebas superadas, 0 fallidas y 8 advertencias existentes de Pandas.

Las HU-31 y HU-42 incorporan un total de 7 pruebas automáticas nuevas.

Las funcionalidades de referencia y visualización provisional están implementadas y probadas. La integración con el modelo definitivo queda pendiente del desarrollo del equipo de Machine Learning.
