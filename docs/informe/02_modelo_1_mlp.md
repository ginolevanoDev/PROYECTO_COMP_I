# 2. Modelo 1: red neuronal multicapa (MLP) creada desde cero (HU-32)

Notebook: `notebooks/modelo_1_mlp.ipynb`. Código: `src/models/mlp.py`. Pruebas: `tests/funcionales/test_hu32_mlp.py`.

## 2.1 Arquitectura y justificación

Un **perceptrón multicapa (MLP)** es una red neuronal de capas densas: cada neurona calcula una combinación lineal de las salidas de la capa anterior y le aplica una función de activación no lineal. Se entrena desde cero, sin pesos preentrenados, con `MLPRegressor` de scikit-learn (retropropagación y optimizador Adam). Se eligió como primer modelo porque aprende relaciones no lineales e interacciones entre variables (el efecto de un cambio de viento depende del nivel de potencia, por la forma de la curva de la turbina) y porque es de una familia distinta a la del Modelo 2 (árboles), lo que hace la comparación más informativa.

**Arquitectura final** (elegida en la búsqueda del apartado 2.3):

| Capa | Neuronas | Activación |
|---|---|---|
| Entrada | 55 (una por variable `f_*`, escaladas) | — |
| Oculta | 64 | ReLU |
| Salida | 1 | Lineal (cambio de potencia escalado) |

En total, 3.649 parámetros entrenables. Una sola capa oculta de 64 neuronas ganó a las redes de 2 y 3 capas: con unas 21.000 filas de entrenamiento, una red pequeña basta y sobreajusta menos.

**Predecir el cambio, no la potencia.** El modelo final (`MLPIncremental`) entrena la red con `y_t15 − potencia(t)` y predice `potencia(t) + cambio`, igual que el Modelo 2. Predecir la potencia directamente fallaba en la validación cruzada (experimentos 1 y 2 del apartado 2.5): la red tenía que aprender el nivel de potencia (unos 16.000 kW) con un error de pocos cientos, y en los primeros folds, con pocos días de entrenamiento, se equivocaba de nivel. Con el cambio, el nivel lo da el dato actual y la red solo aprende cuánto subirá o bajará la potencia. La decisión se tomó con la validación cruzada, sin usar el test.

**Diferencias con el Modelo 2 (Gradient Boosting, HU-33):**

| | MLP | Gradient Boosting |
|---|---|---|
| Familia | Red neuronal densa | Ensamble de árboles |
| Forma de la relación | Funciones suaves y continuas | Por umbrales (escalones) |
| Escalado | Obligatorio (va dentro del modelo) | No lo necesita |
| Fuera del rango visto | Extrapola de forma suave, aunque sin garantías | Se queda en el último valor visto |
| Interpretación | Opaca (pesos) | Importancia de variables directa (HU-35) |
| Sensibilidad | Alta a la tasa de aprendizaje y al tamaño de lote | Baja |
| Entrenamiento final | 6,3 s | 0,7 s |
| Predicción del test completo | 4 ms | 23 ms |

## 2.2 Variables y preprocesamiento

- Datos: `data/processed/dataset_modelado.parquet` (HU-71). Train: 20.947 instantes (01/04 a 12/06/2026); test: 5.238 instantes (12/06 a 01/07/2026), con el corte de `reports/metrics/split.json`, el mismo que el resto de modelos.
- Variables: las 55 `f_*` del dataset (lista y fórmulas en `docs/design/features.md`): potencia actual y retardada, estadísticos de ventana y diferencias, viento ERA5 a 100 m y su dirección, demanda, viento de las estaciones, hora, día de la semana y UV. Objetivo: `y_t15`.
- Preprocesamiento, todo **dentro del modelo** para que viaje en el `.pkl`:
  1. **Escalado de las variables** con `StandardScaler` (media 0, desviación 1), ajustado solo con los datos de entrenamiento. Es obligatorio en una red neuronal: las variables van de −1 a 1 (seno y coseno de la hora) a decenas de miles (kW), y sin escalar las de mayor magnitud dominan los gradientes.
  2. **Objetivo = cambio de potencia en 15 minutos** (`y_t15 − f_park_kw_lag0`).
  3. **Escalado del objetivo** (media 0, desviación 1). La salida lineal de la red empieza cerca de 0; pedirle miles de kW obliga a pesos muy grandes y frena el aprendizaje (experimento 1 frente a 2).

## 2.3 Hiperparámetros

Búsqueda aleatoria (`RandomizedSearchCV`) de 30 combinaciones con la validación cruzada temporal de HU-34 (`TimeSeriesSplit(n_splits=5, gap=3)`) y RMSE como métrica, solo con train. Duró 258 s. Todas las combinaciones están en `reports/metrics/modelo_1_mlp_busqueda.csv`.

| Hiperparámetro | Rango explorado | Valor final | Comentario |
|---|---|---|---|
| `hidden_layer_sizes` | (32), (64), (64, 32), (128, 64), (128, 64, 32) | (64) | Una capa oculta de 64 neuronas |
| `alpha` (L2) | Log-uniforme entre 1e-6 y 1e-2 | 0,0073 | La curva de validación es casi plana en todo el rango (apartado 2.6) |
| `learning_rate_init` | 1e-4, 3e-4, 1e-3, 3e-3 | 1e-4 | Pasos pequeños y estables |
| `batch_size` | 64, 256, 1.024 | 256 | |
| `max_iter` (épocas máximas) | 100, 200, 400 | 200 | El entrenamiento final se detuvo en la época 181 |

Las 10 mejores combinaciones quedan entre 91,0 y 95,2 kW de RMSE en validación cruzada, con desviaciones de unos 16 a 20 kW: el resultado no depende de un ajuste fino.

## 2.4 Configuración de entrenamiento

| Elemento | Valor |
|---|---|
| Pérdida | Error cuadrático medio (MSE), coherente con el RMSE |
| Optimizador | Adam, tasa de aprendizaje inicial 1e-4 |
| Tamaño de lote | 256 |
| Épocas | Máximo 200; se detuvo en la 181 porque la pérdida de entrenamiento dejó de bajar (`tol=1e-4` durante 10 épocas) |
| Regularización | L2 (`alpha=0,0073`) |
| Semilla | `random_state=42`; dos ejecuciones dan las mismas predicciones (RNF-04, comprobado en los tests) |

**Parada temprana desactivada.** La de `MLPRegressor` (`early_stopping=True`) separa un 10 % de los datos **al azar** como validación, mezclando instantes de distintos días, lo que rompe el orden temporal (protocolo de ajuste, `docs/design/protocolo_ajuste.md`). Se desactivó y el número máximo de épocas se buscó como un hiperparámetro más. Solo se mantiene el criterio que para cuando la pérdida **de entrenamiento** se estabiliza, que no mira datos de validación.

## 2.5 Historial de cambios durante el desarrollo

RMSE medio y desviación en los 5 folds de validación cruzada (nunca con test). Los experimentos 1 a 4 usan el punto de partida de la tarjeta: capas (64, 32), ReLU, Adam con tasa 1e-3, lote 256 y 200 épocas.

| Exp. | Cambio | RMSE CV (kW) | Decisión |
|---|---|---|---|
| 0 | Persistencia: potencia(t+15) = potencia(t) | 196,6 ± 32,6 | Referencia |
| 1 | MLP que predice la potencia, en kW sin escalar | 2.274,6 ± 3.167,9 | Descartado: no converge |
| 2 | MLP que predice la potencia, objetivo escalado | 459,2 ± 182,3 | Descartado: peor que la persistencia |
| 3 | MLP que predice el **cambio** de potencia, objetivo escalado | 111,7 ± 27,6 | Se adopta |
| 4 | Igual que 3, con activación tanh en lugar de ReLU | 120,5 ± 34,5 | Se mantiene ReLU |
| 5 | **Igual que 3, con la mejor combinación de la búsqueda (final)** | **91,0 ± 16,0** | Modelo final |

Por fold:

| Fold | Validación | Persistencia | MLP potencia (exp. 2) | MLP cambio (exp. 3) | MLP final (exp. 5) |
|---|---|---|---|---|---|
| 1 | 13/04 a 25/04 | 197,1 | 775,6 | 152,9 | 104,1 |
| 2 | 25/04 a 07/05 | 209,5 | 455,1 | 113,9 | 98,8 |
| 3 | 07/05 a 19/05 | 149,3 | 502,5 | 89,4 | 68,1 |
| 4 | 19/05 a 31/05 | 179,2 | 260,0 | 74,9 | 75,9 |
| 5 | 31/05 a 12/06 | 247,7 | 303,0 | 127,7 | 108,2 |

El MLP final mejora a la persistencia en los cinco folds. La búsqueda redujo sobre todo el error y la variabilidad de los primeros folds (fold 1: de 152,9 a 104,1 kW), los que se entrenan con menos días.

## 2.6 Métricas en train y test, y diagnóstico

| Métrica | Train | Test | Persistencia (test) |
|---|---|---|---|
| RMSE (kW) | 82,4 | **119,0** | 275,0 |
| MAE (kW) | 41,6 | 61,6 | 197,0 |
| R² | 1,000 | 0,999 | 0,992 |
| Sesgo (kW) | 1,7 | 2,7 | 0,5 |
| MAE en rampas (kW) | 137,1 | 177,8 | 683,7 |

- **Skill frente a persistencia: 0,567.** El modelo reduce el RMSE de test un 56,7 % y el error en rampas (cambios de más de 500 kW en 15 minutos) de 683,7 a 177,8 kW.
- **Generalización.** El gap entre test y train es de 36,6 kW. El test es un periodo más difícil para todos los métodos: la persistencia pasa de 196,6 kW en validación cruzada a 275,0 kW en test. La mejora relativa se mantiene: skill de 0,54 en validación cruzada (91,0 frente a 196,6 kW) y de 0,57 en test.
- **Sin sobreajuste** (figuras 2.7 a 2.10):
  - Curva por épocas (folds 1 a 4 frente al fold 5): la validación baja hasta unos 110 kW en las primeras 25 épocas y luego se mantiene plana (mínimo de 109,3 kW en la época 78; 110,1 kW en la 181). No repunta aunque el error de ajuste siga bajando, así que entrenar hasta la época 181 no perjudica.
  - Curva de regularización: el RMSE de validación es casi igual para `alpha` entre 1e-6 y 1e-2 (91,0 a 91,1 kW) y mejora algo con `alpha=1` (88,5 kW). La mejora (2,5 kW) es muy inferior a la desviación entre folds (16 kW), así que no se cambió el modelo: no es una diferencia significativa.
  - Curva por cantidad de datos: el error de ajuste baja de 95,0 a 77,8 kW al pasar de 3.489 a 17.453 filas, y la validación depende sobre todo de lo difícil que sea cada periodo (68,1 kW en el fold 3, 108,2 en el 5), no de la cantidad de datos.
- **Sin infraajuste:** redes más grandes (128, 64) o (128, 64, 32) no mejoran la validación en la búsqueda.
- **El R² no discrimina.** También la persistencia supera 0,99, porque la serie es muy suave; la comparación se hace con el RMSE, la skill y el MAE en rampas.
- **Frente al Modelo 2** (mismo test): el Gradient Boosting tiene algo menos de RMSE (115,7 frente a 119,0 kW) y el MLP algo menos de error en rampas (177,8 frente a 184,8 kW). Las diferencias son pequeñas frente a la variabilidad entre folds; la selección del mejor modelo se hace en la comparativa (HU-36).

## 2.7 Errores relevantes y limitaciones

**Error según el minuto de la hora** (figura 2.11). `park_kw` sale de ERA5 horario interpolado linealmente a 5 minutos (`docs/design/features.md`): dentro de cada hora la serie es casi una recta hacia el valor de la hora siguiente, y el modelo la prolonga con la potencia actual y sus cambios recientes.

| Minuto del instante t | MAE MLP (kW) | MAE persistencia (kW) |
|---|---|---|
| :05 a :45 (t y t+15 en el mismo tramo horario) | entre 35,5 y 43,8 | entre 199,2 y 206,9 |
| :50 | 65,3 | 170,4 |
| :55 | 130,5 | 167,2 |
| :00 (empieza un tramo nuevo) | 205,3 | 199,1 |

- Con t y t+15 en el mismo tramo horario, el MAE medio es de 37,5 kW. Cuando cambia el tramo (:00, :50 y :55) sube a 133,7 kW, y a las :00 el modelo no mejora a la persistencia: el nuevo tramo depende de un valor horario de ERA5 que todavía no se conoce.
- Por eso **18 de los 20 peores instantes del test caen en hora en punto** y los otros 2 a las :55 (tabla `top_errores` del notebook). Son cambios bruscos de pendiente que ningún dato hasta t anticipa.

- **Consecuencia:** las métricas describen la predicción de una potencia estimada a partir de ERA5 interpolado. No permiten determinar qué error se obtendría con producción medida ni asegurar que la interpolación afecta por igual a todos los modelos o mantiene su clasificación.

**Otras limitaciones**

- `park_kw` es una potencia estimada con ERA5, la curva Vestas V90 y el factor 0,76: el modelo aprende esa estimación, no la producción real.
- Solo hay tres meses de datos (abril a junio de 2026), sin estaciones del año ni episodios extremos fuera de ese periodo.
- El modelo necesita `f_park_kw_lag0` (la potencia actual) para predecir.
- Como toda red neuronal, el resultado depende algo de la semilla y de la tasa de aprendizaje; se fijó la semilla 42 y se eligió la tasa más baja, la más estable.

## 2.8 Figuras

Todas en `reports/figures/`, a 150 ppp:

| Figura | Fichero | Qué muestra |
|---|---|---|
| 2.1 | `mlp_1_real_vs_predicho.png` | Potencia real frente a predicha en test, con la diagonal |
| 2.2 | `mlp_2_serie_3_dias.png` | Primeros 3 días del test, real y predicha |
| 2.3 | `mlp_3_residuos_tiempo.png` | Residuos (predicho − real) a lo largo del test |
| 2.4 | `mlp_4_histograma_residuos.png` | Distribución de los residuos |
| 2.5 | `mlp_5_mae_por_hora.png` | MAE por hora local de Aruba |
| 2.6 | `mlp_6_residuos_vs_viento.png` | Residuos por tramos de viento a 100 m |
| 2.7 | `mlp_curva_epocas.png` | RMSE de ajuste y validación según las épocas |
| 2.8 | `mlp_curva_perdida.png` | Pérdida de entrenamiento del modelo final por época |
| 2.9 | `mlp_curva_alpha.png` | Curva de validación de la regularización L2 |
| 2.10 | `mlp_curva_aprendizaje.png` | RMSE de ajuste y validación según la cantidad de datos |
| 2.11 | `mlp_error_por_minuto.png` | MAE según el minuto de la hora, MLP frente a persistencia |

## 2.9 Exportación y uso

- Modelo: `models/modelo_1_mlp.pkl` (0,13 MB), guardado con `export.guardar_modelo` (HU-39). Contiene el modelo completo (escalado de variables y objetivo, red y suma de la potencia actual), la lista de las 55 variables en orden, el objetivo (`y_t15`) y las versiones de las librerías.
- Métricas: `reports/metrics/modelo_1_mlp.json`. Predicciones de train y test: `reports/predictions/modelo_1_mlp.parquet`.
- Dependencias: Python 3.13, scikit-learn 1.9.1, numpy, pandas y joblib (`requirements.txt`). Para cargarlo hay que poder importar `src.models.mlp`, es decir, ejecutar desde la raíz del repositorio o añadirla a `sys.path`.

Ejemplo de carga y predicción (último apartado del notebook):

```python
from src.models.export import cargar_modelo, predecir

paquete = cargar_modelo("models/modelo_1_mlp.pkl")
prediccion_kw = predecir(paquete, datos)   # datos: DataFrame con las 55 columnas f_*
```
