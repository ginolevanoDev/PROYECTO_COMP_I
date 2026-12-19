# 3. Modelo 2: Gradient Boosting (HU-33 y HU-35)

Notebook: `notebooks/modelo_2_gbm.ipynb`. Código: `src/models/gbm.py`. Pruebas: `tests/funcionales/test_hu33_gbm.py`.

## 3.1 Algoritmo y justificación

**Gradient Boosting** es un ensamble de árboles de decisión entrenados en serie. Parte de la potencia media y añade árboles pequeños uno detrás de otro; cada árbol aprende el error que dejan los anteriores, y su aportación se multiplica por la tasa de aprendizaje. La predicción es la suma de todas esas correcciones. Se usa `HistGradientBoostingRegressor` de scikit-learn, que agrupa cada variable en un máximo de 255 tramos antes de entrenar y por eso entrena en segundos.

**Predecir el cambio, no la potencia.** Un árbol solo devuelve valores que ha visto al entrenar. La primera versión predecía la potencia directamente y fallaba en los primeros folds de la validación cruzada, entrenados con pocos días que no cubrían todo el rango de potencias (RMSE de 2.051,6 kW en el fold 1). La versión final, `GradientBoostingIncremental`, entrena los árboles con `y_t15 − potencia(t)` y predice `potencia(t) + cambio`. El nivel lo da el dato actual, igual que en la persistencia, y los árboles solo aprenden cuánto va a subir o bajar la potencia en 15 minutos, un rango acotado que sí aparece al entrenar. La decisión se tomó con la validación cruzada (apartado 3.5), sin usar el test.

**Diferencias con el Modelo 1 (MLP, HU-32):**

| | Gradient Boosting | MLP |
|---|---|---|
| Familia | Ensamble de árboles | Red neuronal densa |
| Forma de la relación | Por umbrales: encaja con la curva de potencia (arranque, zona creciente, saturación) | Funciones suaves |
| Escalado de variables | No lo necesita | Obligatorio |
| Variables irrelevantes | Las ignora con facilidad | Pueden añadir ruido |
| Interpretación | Importancia de variables directa (HU-35) | Más opaca |
| Coste de entrenamiento | Alrededor de 1 s | Mayor |
| Limitación | No predice fuera del rango visto al entrenar (resuelto prediciendo el cambio) | Sensible a la escala y a los hiperparámetros de optimización |

## 3.2 Variables y preprocesamiento

- Datos: `data/processed/dataset_modelado.parquet` (HU-71). Train: 20.947 instantes (01/04 a 12/06/2026); test: 5.238 instantes (12/06 a 01/07/2026), con el corte de `reports/metrics/split.json`.
- Variables: las 55 `f_*` del dataset, sin transformar (lista y fórmulas en `docs/design/features.md`). Objetivo: `y_t15`.
- Preprocesamiento: ninguno. Los árboles comparan cada variable con un umbral y no les afecta la escala, así que no hay `Pipeline`. El único paso adicional, sumar la potencia actual al cambio predicho, va dentro del propio modelo y viaja en el `.pkl`.

## 3.3 Hiperparámetros

Búsqueda aleatoria (`RandomizedSearchCV`) de 40 combinaciones con la validación cruzada temporal de HU-34 (`TimeSeriesSplit(n_splits=5, gap=3)`) y RMSE como métrica, solo con train. Todas las combinaciones están en `reports/metrics/modelo_2_gbm_busqueda.csv`.

| Hiperparámetro | Rango explorado | Valor final | Comentario |
|---|---|---|---|
| `learning_rate` | 0,01; 0,03; 0,05; 0,1; 0,2 | 0,03 | Correcciones pequeñas: generaliza mejor que 0,1 o 0,2 |
| `max_iter` (árboles) | 200, 500, 1.000 | 200 | Con 0,03 bastan 200; la curva por árbol se estabiliza antes (figura 3.8) |
| `max_leaf_nodes` | 15, 31, 63, 127 | 15 | Árboles pequeños; la curva de validación es casi plana (86,6 a 87,1 kW) |
| `max_depth` | Sin límite, 4, 6, 8 | 8 | Con 15 hojas apenas limita |
| `min_samples_leaf` | 20, 50, 100, 200 | 100 | Hojas con al menos 100 instantes: evita aprender casos aislados |
| `l2_regularization` | 0; 0,1; 1; 10 | 10 | La mayor regularización del rango |

Las combinaciones mejor situadas son todas regularizadas (tasa baja, hojas grandes o L2 alta), y las 10 primeras quedan entre 86,6 y 89,8 kW: el resultado no depende de un ajuste fino.

## 3.4 Configuración de entrenamiento

- Pérdida: error cuadrático (`squared_error`), coherente con el RMSE.
- Semilla: `random_state=42`. Dos ejecuciones dan las mismas métricas (RNF-04).
- **Parada temprana interna desactivada**, porque separa su validación al azar (protocolo de ajuste, `docs/design/protocolo_ajuste.md`). El número de árboles se elige en la búsqueda.
- Modelo final: mejores hiperparámetros, entrenado con todo el train en alrededor de 1 s.

## 3.5 Historial de cambios durante el desarrollo

RMSE medio y desviación en los 5 folds de validación cruzada (nunca con test):

| Exp. | Cambio | RMSE CV (kW) |
|---|---|---|
| 0 | Persistencia: potencia(t+15) = potencia(t) | 196,6 ± 32,6 |
| 1 | GB que predice la potencia, valores por defecto de scikit-learn | 549,8 ± 773,8 |
| 2 | GB que predice la potencia, mejor combinación de la búsqueda | 543,2 ± 760,7 |
| 3 | GB que predice el cambio de potencia, valores por defecto | 91,4 ± 20,3 |
| 4 | **GB que predice el cambio de potencia, mejor combinación de la búsqueda (final)** | **86,6 ± 15,8** |
| 5 | Selección de variables (HU-35): ningún subconjunto mejora a las 55 | 86,6 ± 15,8 |

Por fold, el modelo que predice la potencia falla cuando ha entrenado con pocos días; el que predice el cambio mejora a la persistencia en los cinco:

| Fold | Validación | Persistencia | GB potencia (exp. 2) | GB cambio (exp. 4) |
|---|---|---|---|---|
| 1 | 13/04 a 25/04 | 197,1 | 2.051,6 | 97,0 |
| 2 | 25/04 a 07/05 | 209,5 | 356,8 | 100,7 |
| 3 | 07/05 a 19/05 | 149,3 | 116,2 | 65,6 |
| 4 | 19/05 a 31/05 | 179,2 | 75,0 | 69,1 |
| 5 | 31/05 a 12/06 | 247,7 | 116,5 | 100,6 |

## 3.6 Métricas en train y test, y diagnóstico

| Métrica | Train | Test | Persistencia (test) |
|---|---|---|---|
| RMSE (kW) | 80,6 | **115,7** | 275,0 |
| MAE (kW) | 35,5 | 56,0 | 197,0 |
| R² | 1,000 | 0,999 | 0,992 |
| Sesgo (kW) | 0,0 | −0,6 | 0,5 |
| MAE en rampas (kW) | 143,7 | 184,8 | 683,7 |

- **Skill frente a persistencia: 0,579.** El modelo reduce el RMSE de test un 57,9 % y el error en rampas (cambios de más de 500 kW en 15 minutos) de 683,7 a 184,8 kW.
- **Generalización.** El gap entre test y train es de 35,2 kW. El test es un periodo más difícil para todos los métodos: la persistencia pasa de 196,6 kW en validación cruzada a 275,0 kW en test. Aun así, la mejora relativa se mantiene: skill de 0,56 en validación cruzada (86,6 frente a 196,6 kW) y de 0,58 en test. Las curvas no muestran sobreajuste: en la curva por árbol, la validación baja hasta el final sin repuntar (100,6 kW con 200 árboles), y el error de ajuste nunca cae muy por debajo del de validación (figuras 3.8 a 3.10). Tampoco hay infraajuste: en la búsqueda, más árboles (1.000) u hojas más grandes no mejoran la validación.
- **El R² no discrimina.** También la persistencia supera 0,99, porque la serie es muy suave; por eso la comparación se hace con el RMSE, la skill y el MAE en rampas.
- **Referencias del equipo** con el mismo corte de test: regresión lineal con 4 retardos ≈ 121 kW (tarjeta EP-07) y Ridge con todas las variables ≈ 119 kW (`docs/design/features.md`). El Gradient Boosting las mejora poco: casi toda la ganancia sobre la persistencia la puede captar ya un modelo lineal, por la limitación del apartado 3.8.

## 3.7 Importancia de variables y selección (HU-35)

Importancia por permutación (`n_repeats=10`): un modelo entrenado en los folds 1 a 4, evaluado en el fold 5 de validación (nunca en test). Mide cuánto sube el RMSE al barajar cada variable. Resultado completo en `reports/metrics/importancia_variables.csv`.

| Variable | Aumento del RMSE (kW) |
|---|---|
| `f_park_kw_lag0` (potencia actual, base del modelo) | 5.445,5 |
| `f_park_kw_diff1` (cambio de potencia en los últimos 5 min) | 181,2 |
| `f_ws100_ms_diff1` (cambio del viento a 100 m en 5 min) | 19,5 |
| `f_hora_sin`, `f_hora_cos` (hora local) | 4,3 y 2,4 |
| Resto | menos de 1,5 cada una |

Comprobaciones que pedía la tarjeta:

- **Viento de las estaciones** (`f_ws_estaciones_media_*`): no aporta (0,04 kW en total), como anticipaba el EDA (correlación casi nula con `park_kw`).
- **Variables temporales y UV (HU-27):** aportan poco (6,8 kW en total), sobre todo la hora.
- **Retardos:** basta con la potencia actual y su cambio en los últimos 5 minutos. Los retardos largos y las ventanas apenas cuentan, y la demanda tampoco (0,2 kW).
- 27 de las 55 variables tienen un efecto que no supera su propia desviación: son prescindibles para este modelo.

**Experimento de selección** (reentrenar con las k variables más importantes; RMSE en CV, kW):

| Variables | 5 | 10 | 20 | 55 (todas) |
|---|---|---|---|---|
| RMSE CV | 87,1 ± 16,8 | 86,8 ± 16,6 | 86,9 ± 16,4 | 86,6 ± 15,8 |

**Decisión:** las diferencias (menos de 1 kW) quedan muy por debajo de la desviación entre folds (unos 16 kW). El modelo final usa las 55 variables, para que sea comparable con el resto y cumpla el contrato común, pero se documenta que con las 10 más importantes daría el mismo resultado. La recomendación no obliga a los demás modelos.

## 3.8 Errores relevantes y limitaciones

**Error según el minuto de la hora** (figura 3.11). `park_kw` sale de ERA5 horario interpolado linealmente a 5 minutos (limitación ya recogida en `docs/design/features.md`). Dentro de cada hora la serie es casi una recta hacia el valor de la hora siguiente, y el modelo la prolonga con la potencia actual y su cambio en los últimos 5 minutos, que son justo sus dos variables más importantes:

| Minuto del instante t | MAE GB (kW) | MAE persistencia (kW) |
|---|---|---|
| :05 a :45 (t y t+15 en el mismo tramo horario) | entre 27,5 y 35,5 | entre 199,2 y 206,9 |
| :50 | 63,6 | 170,4 |
| :55 | 129,2 | 167,2 |
| :00 (empieza un tramo nuevo) | 203,5 | 199,1 |

- Cuando t y t+15 caen en el mismo tramo horario, el MAE es de 30,5 kW de media. Cuando cambia el tramo (:00, :50 y :55) sube a 132,1 kW, y a las :00 el modelo no mejora a la persistencia: el nuevo tramo depende de un valor horario de ERA5 que todavía no se conoce.
- Por eso 19 de los 20 peores instantes del test (`top_errores` en el notebook) caen en hora en punto, y el otro a las :55.

- **Consecuencia:** las métricas describen la predicción de una potencia estimada a partir de ERA5 interpolado. No permiten determinar qué error se obtendría con producción medida ni asegurar que la interpolación afecta por igual a todos los modelos o mantiene su clasificación.

**Otras limitaciones**

- `park_kw` es una potencia estimada con ERA5, la curva Vestas V90 y el factor 0,76; el modelo aprende esa estimación, no la producción real.
- Solo hay tres meses de datos (abril a junio de 2026). No hay estaciones del año ni episodios extremos fuera de ese periodo.
- El modelo necesita `f_park_kw_lag0` (la potencia actual) para predecir: si falta, no hay predicción.

## 3.9 Figuras

Todas en `reports/figures/`, a 150 ppp:

| Figura | Fichero | Qué muestra |
|---|---|---|
| 3.1 | `gbm_1_real_vs_predicho.png` | Potencia real frente a predicha en test, con la diagonal |
| 3.2 | `gbm_2_serie_3_dias.png` | Primeros 3 días del test, real y predicha |
| 3.3 | `gbm_3_residuos_tiempo.png` | Residuos (predicho − real) a lo largo del test |
| 3.4 | `gbm_4_histograma_residuos.png` | Distribución de los residuos |
| 3.5 | `gbm_5_mae_por_hora.png` | MAE por hora local de Aruba |
| 3.6 | `gbm_6_residuos_vs_viento.png` | Residuos por tramos de viento a 100 m |
| 3.7 | `importancia_variables.png` | Importancia por permutación (HU-35) |
| 3.8 | `gbm_curva_iteraciones.png` | RMSE de ajuste y validación según el número de árboles |
| 3.9 | `gbm_curva_max_leaf_nodes.png` | Curva de validación del tamaño de los árboles |
| 3.10 | `gbm_curva_aprendizaje.png` | RMSE según la cantidad de datos de entrenamiento |
| 3.11 | `gbm_error_por_minuto.png` | MAE según el minuto de la hora, frente a la persistencia |

## 3.10 Exportación y ejemplo de carga

- Modelo: `models/modelo_2_gbm.pkl` (0,48 MB), guardado con `export.guardar_modelo` (HU-39). Incluye el modelo, la lista ordenada de las 55 variables, el objetivo (`y_t15`), las versiones de Python y las librerías, y la fecha.
- Métricas: `reports/metrics/modelo_2_gbm.json` (contrato EP-07). Predicciones de train y test: `reports/predictions/modelo_2_gbm.parquet`.
- El modelo es una clase propia (`GradientBoostingIncremental`), así que para cargarlo hay que poder importar `src.models.gbm`, es decir, ejecutar desde la raíz del repositorio.
- Predecir los 5.238 instantes de test lleva unas decenas de milisegundos (el valor medido está en el JSON).

```python
import pandas as pd
from src.models.export import cargar_modelo, predecir

paquete = cargar_modelo("models/modelo_2_gbm.pkl")
datos = pd.read_parquet("data/processed/dataset_modelado.parquet")
prediccion_kw = predecir(paquete, datos.tail(5))   # potencia del parque dentro de 15 minutos
```
