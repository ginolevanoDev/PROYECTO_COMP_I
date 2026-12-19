# Protocolo común de ajuste de hiperparámetros (HU-34)

Aplica a todos los modelos de la entrega de modelos (EP-07): MLP (HU-32), Gradient Boosting (HU-33) y LSTM (HU-70). El objetivo es que los tres se ajusten igual y que la comparativa (HU-36) sea justa.

## 1. Datos

- Dataset: `data/processed/dataset_modelado.parquet` (HU-71). Una fila por instante, variables `f_*`, objetivo principal `y_t15`.
- Solo se ajusta con las filas de train: `datos_train(df)` de `src/models/split.py` las devuelve en orden cronológico.
- El corte train/test es el de `reports/metrics/split.json` (HU-30), el mismo para todos.

## 2. Validación

- **Modelos de scikit-learn (MLP y Gradient Boosting):** `cv=cv_temporal()`, que es `TimeSeriesSplit(n_splits=5, gap=3)`. Cada fold valida con fechas posteriores a las de ajuste y deja 3 instantes (15 min) en medio, para que el objetivo y(t+15) de la última fila de ajuste no caiga en la validación. Los folds concretos se guardan con `describir_folds(..., ruta="reports/metrics/cv_folds.json")`.
- **Modelos con parada temprana propia (LSTM):** `validacion_final(df_train)`, que separa el último 15 % de train en orden temporal, con el mismo hueco de 15 min.
- **Prohibido:** K-Fold aleatorio o cualquier validación que mezcle el orden temporal.
- **Ojo con la parada temprana interna** de `MLPRegressor` y de `HistGradientBoostingRegressor`: separa su propia validación al azar dentro de los datos de ajuste. La nota de la validación cruzada sigue siendo honesta, porque se mide en el fold de validación, pero el número de iteraciones se elige con datos desordenados. O se desactiva y el número de iteraciones se busca como un hiperparámetro más, o se documenta (tarjeta HU-32).

## 3. Reglas comunes

| Regla | Valor |
|---|---|
| Métrica de selección | `scoring="neg_root_mean_squared_error"` (RMSE en kW) |
| Semilla | 42 (`random_state=42`; en PyTorch, `torch.manual_seed(42)` y `np.random.seed(42)`) |
| Búsqueda | `RandomizedSearchCV`: unas 30 combinaciones en el MLP y unas 40 en el Gradient Boosting. En la LSTM, de 8 a 12 combinaciones sobre `validacion_final` |
| Resultado de la búsqueda | Se guarda `cv_results_` en CSV y la media y desviación del RMSE del mejor modelo van al JSON de métricas (`"cv": {"rmse_media", "rmse_std"}`) |
| Modelo final | Se reentrena con los mejores hiperparámetros sobre todo el train |
| Test | **Se usa una sola vez, al final**, para las métricas de test. Ninguna decisión (hiperparámetros, variables, épocas) se toma mirándolo |

## 4. Tabla de experimentos

Cada modelo lleva en su notebook y en su sección del informe una tabla de los cambios hechos durante el desarrollo:

| Exp. | Cambio respecto al anterior | RMSE CV medio (kW) | Desv. (kW) | Decisión |
|---|---|---|---|---|
| 1 | Configuración inicial | | | |
| 2 | ... | | | |

## 5. Memoria y `n_jobs` (RNF-02, 8 GB de RAM)

- El dataset de modelado ocupa unos 12 MB en memoria (26.185 filas × 55 variables en `float64`), así que cada copia que hace un proceso de la búsqueda es pequeña.
- **Gradient Boosting:** `n_jobs=1` en `RandomizedSearchCV`. `HistGradientBoostingRegressor` ya usa varios núcleos por dentro, y lanzar además varios procesos los satura sin ganar tiempo.
- **MLP:** `n_jobs=-1` (todos los núcleos) o un número fijo, por ejemplo 4.
- **LSTM:** sin búsqueda en paralelo; las combinaciones se prueban una detrás de otra en CPU.
