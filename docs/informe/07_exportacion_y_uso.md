# 7. Exportación, ejecución y uso de los modelos

## 7.1 Entorno y dependencias

Las pruebas automatizadas se han ejecutado en macOS con
Python 3.13.7, utilizando el entorno virtual `.venv313`.

`requirements.txt` recoge las dependencias principales.
`requirements-lock.txt` recoge las versiones instaladas en
el entorno comprobado.

Desde la raíz del repositorio:

```bash
python3.13 -m venv .venv313
source .venv313/bin/activate
python -m pip install -r requirements-lock.txt
```

El entorno requiere PyTorch para utilizar la LSTM.

## 7.2 Obtención de los archivos

Para clonar el repositorio y descargar los archivos gestionados
mediante Git LFS:

```bash
git clone https://github.com/ginolevanoDev/PROYECTO_COMP_I.git
cd PROYECTO_COMP_I
git lfs install
git lfs pull
```

Debe seleccionarse la rama o versión correspondiente a esta entrega.
Los archivos de entrada deben estar disponibles en las rutas
definidas en `config/config.yaml`.

## 7.3 Preparación de los datos

Desde la raíz del repositorio:

```bash
python scripts/run_pipeline.py
```

El comando ejecuta la limpieza, la integración meteorológica
y la construcción de variables y objetivos futuros.

Genera:

- `data/interim/clean.parquet`
- `data/processed/dataset_5min.parquet`
- `data/processed/dataset_modelado.parquet`
- `reports/metrics/split.json`

Si el dataset integrado ya existe y solo se necesita reconstruir
el dataset de modelado:

```bash
python scripts/run_features.py
```

## 7.4 Entrenamiento

Para MLP y Gradient Boosting, abrir los siguientes notebooks,
seleccionar el entorno del proyecto y ejecutar todas las celdas
desde un kernel reiniciado:

1. `notebooks/modelo_1_mlp.ipynb`
2. `notebooks/modelo_2_gbm.ipynb`

Para reproducir el entrenamiento de la configuración LSTM
seleccionada y generar sus gráficos:

```bash
python scripts/evaluar_lstm_final.py
python scripts/graficos_lstm.py
```

La búsqueda de configuraciones LSTM se encuentra en:

```bash
python scripts/buscar_hiperparametros_lstm.py
python scripts/afinar_finalistas_lstm.py
```

El notebook `notebooks/modelo_3_lstm.ipynb` presenta los
resultados y gráficos guardados. Su ejecución actual no sustituye
la ejecución de los scripts de entrenamiento.

Las ejecuciones de entrenamiento pueden sobrescribir los
modelos y resultados existentes. Para comprobar reproducibilidad,
deben conservarse por separado los resultados de cada ejecución.

## 7.5 Modelos exportados

| Archivo | Modelo | Entrada | Objetivo |
|---|---|---|---|
| `models/modelo_1_mlp.pkl` | MLP | 55 variables, ordenadas según el paquete exportado | Potencia estimada a 15 minutos |
| `models/modelo_2_gbm.pkl` | Gradient Boosting | 55 variables, ordenadas según el paquete exportado | Potencia estimada a 15 minutos |
| `models/lstm_final.pkl` | LSTM | Secuencias de 12 registros con 6 variables | Potencia estimada a 15 minutos |

MLP y Gradient Boosting se guardan mediante `joblib`, utilizando
las funciones de `src.models.export`. Los paquetes incluyen
el modelo, las variables de entrada, el objetivo y las versiones.

La LSTM se guarda mediante `pickle` y contiene la red entrenada
y los escaladores. Necesita que pueda importarse `src.models.lstm`.

Los tres modelos utilizan el preprocesamiento almacenado durante
el entrenamiento. No debe ajustarse de nuevo al generar predicciones.

## 7.6 Carga y predicción con MLP y Gradient Boosting

Ejecutar desde la raíz del repositorio:

```python
import pandas as pd
from src.models.export import cargar_modelo, predecir

datos = pd.read_parquet(
    "data/processed/dataset_modelado.parquet"
)
ejemplo = datos.loc[datos["split"] == "test"].head(5)

for ruta in [
    "models/modelo_1_mlp.pkl",
    "models/modelo_2_gbm.pkl",
]:
    paquete = cargar_modelo(ruta)
    predicciones = predecir(paquete, ejemplo)
    print(ruta, predicciones)
```

`predecir` selecciona las variables en el orden guardado.
Los resultados expresan potencia estimada en kW a 15 minutos.

## 7.7 Carga y predicción con LSTM

La LSTM utiliza un formato de exportación diferente y no se
carga mediante `src.models.export.cargar_modelo`.

Ejemplo desde la raíz del repositorio:

```python
import pickle
import pandas as pd
import src.models.lstm
from src.models.lstm import preparar_serie_lstm

with open("models/lstm_final.pkl", "rb") as archivo:
    modelo = pickle.load(archivo)

datos = pd.read_parquet(
    "data/processed/dataset_5min.parquet"
)
serie = preparar_serie_lstm(datos)

columnas = [
    "park_kw",
    "ws100_ms",
    "u100",
    "v100",
    "hora_sin",
    "hora_cos",
]

# Una ventana cronológica de 12 registros, sin escalar.
ventana = serie[columnas].iloc[-modelo.ventana:]
X = ventana.to_numpy(dtype="float32")[None, :, :]

prediccion = modelo.predict(X)
print("Potencia estimada a 15 minutos (kW):", prediccion[0])
```

El método `predict` aplica los escaladores almacenados.
Solo deben cargarse archivos `.pkl` de confianza.

## 7.8 Verificaciones realizadas

Se generó el dataset de modelado y se ejecutó:

```bash
python -m pytest tests/ -q -rs
```

En el equipo de Gino, con macOS y Python 3.13.7, se obtuvieron
132 pruebas superadas, sin fallos ni omisiones.

La batería se ejecutó dos veces con el mismo resultado.
Estas ejecuciones corresponden a pruebas automatizadas,
no a dos entrenamientos completos.

### Carga y predicción de los modelos exportados

El 19/12/2026 se cargaron MLP, Gradient Boosting y LSTM en
un proceso nuevo de Python, sin repetir el entrenamiento.

Los tres modelos generaron predicciones numéricas finitas:
cinco predicciones para MLP y GBM y una para LSTM.

En MLP y GBM se mostró un aviso por diferencia de versión:
Python 3.13.18 al exportar y Python 3.13.7 al comprobar.
La carga y la predicción finalizaron correctamente.

### Verificación en copia aislada y entorno nuevo

Se creó una copia del proyecto sin entornos virtuales ni datos
procesados. Se instalaron las dependencias desde requirements-lock.txt.

El pipeline reconstruyó los datos correctamente:
26.185 filas, 55 variables predictoras, 20.947 instantes de
entrenamiento y 5.238 de prueba.

- Tiempo del pipeline: 14,59 segundos.
- Memoria máxima residente reportada: aproximadamente 1,39 GB.
- Pruebas posteriores: 132 superadas, sin fallos ni omisiones.

### Reproducibilidad del entrenamiento LSTM

Se ejecutó dos veces scripts/evaluar_lstm_final.py en el entorno nuevo.

Las métricas de ajuste, validación y test fueron exactamente
iguales entre ambas ejecuciones. La mejor época fue 75 en ambos casos.

- Primera ejecución: 54,65 segundos y aproximadamente 0,71 GB de RAM.
- Segunda ejecución: 52,56 segundos y aproximadamente 0,71 GB de RAM.
- La carga del modelo exportado se verificó en ambas ejecuciones.

Esta comprobación corresponde a una copia local aislada;
no sustituye la verificación desde un clon nuevo de GitHub.

### Reproducibilidad de MLP y Gradient Boosting

Se ejecutó dos veces cada notebook completo en la copia aislada,
utilizando el entorno nuevo.

En ambos modelos coincidieron exactamente las métricas de train,
test y validación cruzada, así como los hiperparámetros seleccionados.

| Ejecución completa | Tiempo | Memoria máxima residente reportada |
|---|---:|---:|
| MLP, primera | 137,92 s | 0,35 GB |
| MLP, segunda | 134,66 s | 0,35 GB |
| Gradient Boosting, primera | 713,48 s | 0,41 GB |
| Gradient Boosting, segunda | 666,70 s | 0,40 GB |

Los tiempos incluyen todas las celdas del notebook, no solo
el ajuste del modelo final.

Junto con la comprobación de LSTM, los tres modelos reprodujeron
sus métricas entre dos ejecuciones en este entorno.

### Ejecución completa del notebook LSTM

El notebook actualizado se ejecutó desde un kernel nuevo
en el entorno de verificación, con código de salida 0.

Incluye un ejemplo ejecutado de carga del archivo
models/lstm_final.pkl y generación de una predicción
sin repetir el entrenamiento.

El notebook ejecutado y su registro se conservan en
reports/verificacion_hu38/.

## 7.9 Estado de integración y verificaciones pendientes

Las comprobaciones de reproducibilidad realizadas se describen
en el apartado 7.8. La repetibilidad de LSTM, MLP y Gradient
Boosting ya está comprobada entre dos ejecuciones en el entorno
descrito en ese apartado.

El notebook comparativo de HU-36 se ejecutó correctamente
con Python 3.13 durante la revisión. Se comprobaron 5.238
instantes comunes para MLP, Gradient Boosting, LSTM y persistencia,
sin cambios en las métricas de la comparativa original. La
comparación conjunta y la selección del mejor modelo se documentan
por separado en HU-36.

Pendientes antes del cierre de HU-38 y de la versión de entrega:

- Confirmar la incorporación a la rama integrada de las
  dependencias, instrucciones y evidencias preparadas en HU-38
  (incluyendo `requirements-lock.txt`, ejemplos del README y
  el flujo de carga/predicción en el notebook LSTM).
- Comprobar el proceso desde un clon nuevo de GitHub de la
  versión integrada (las pruebas sobre ramas o copias locales
  no sustituyen esa comprobación final).
- Completar la revisión e integración del equipo.

## 7.10 Limitaciones
La variable objetivo representa potencia estimada mediante
datos meteorológicos y curvas de aerogeneradores, no producción
eléctrica medida.

La interpolación de datos horarios puede utilizar observaciones
posteriores para construir valores intermedios. Esto limita
la interpretación de las métricas como predicción en tiempo real.

La reproducción numérica puede verse afectada por cambios
de versiones, sistema operativo o hardware. Las comparaciones
deben registrar el entorno utilizado.