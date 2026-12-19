# 5. Comparativa de modelos y selección (HU-36)

Todos los modelos se evalúan con las mismas métricas (`src/models/evaluate.py`), sobre el mismo test
(del 12/06 al 01/07/2026, definido en `reports/metrics/split.json`) y a t+15 minutos. La persistencia (HU-31)
es la línea base: un modelo solo es útil si la mejora.

## 5.1 Tabla comparativa

| modelo | tipo | configuracion | rmse_train | mae_train | r2_train | rmse_test | mae_test | r2_test | gap_rmse | gap_pct | cv_rmse_media | cv_rmse_std | skill | mae_rampas_test | t_entrenamiento_s | t_prediccion_ms | pkl_mb | n_features | observaciones |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| modelo_2_gbm | desde cero | max_iter=200.0, min_samples_leaf=100.0, max_leaf_nodes=15.0, max_depth=8.0, learning_rate… | 80.57 | 35.45 | 1.00 | 115.74 | 55.96 | 1.00 | 35.17 | 43.65 | 86.63 | 15.82 | 0.58 | 184.81 | 0.70 | 23.23 | 0.48 | 55.00 | GradientBoostingIncremental (src/models/gbm.py): HistGradientBoostingRegressor que predice el cambio de potencia en 15 min y lo suma a la potencia actual; sin parada temprana; búsqueda aleatoria de 40 combinaciones con TimeSeriesSplit(5, gap=3). Para cargar el .pkl hace falta poder importar src.models.gbm. Importancia de variables en reports/metrics/importancia_variables.csv. |
| modelo_1_mlp | desde cero | alpha=0.007286653737491046, batch_size=256.0, hidden_layer_sizes=[64], learning_rate_init… | 82.41 | 41.61 | 1.00 | 118.97 | 61.59 | 1.00 | 36.57 | 44.37 | 91.04 | 16.02 | 0.57 | 177.85 | 6.32 | 3.85 | 0.13 | 55.00 | MLPIncremental (src/models/mlp.py): MLPRegressor (ReLU, Adam, L2) con StandardScaler dentro, que predice el cambio de potencia en 15 min (objetivo escalado) y lo suma a la potencia actual; sin parada temprana aleatoria (épocas buscadas como hiperparámetro); búsqueda aleatoria de 30 combinaciones con TimeSeriesSplit(5, gap=3). Para cargar el .pkl hace falta poder importar src.models.mlp. |
| modelo_3_lstm | red recurrente (LSTM) | batch_size=128.0, ventana=12.0, unidades=32.0, capas=1.0, lr=0.001, mejor_epoca=75.0 | 109.55 | 66.89 | 1.00 | 156.41 | 101.21 | 1.00 | 46.86 | 42.77 | – | – | 0.43 | 264.99 | 118.30 | – | 0.05 | – | LSTM de PyTorch (src/models/lstm.py), ventana de 12 pasos de 5 min. Adaptado de lstm_final.json y lstm_test_predictions.csv. No tiene validación cruzada temporal: usó una validación cronológica propia (RMSE 144.7 kW), y su 'train' es el conjunto de ajuste, sin la parte de validación. El .pkl es un PredictorLSTM (no el diccionario de export.py): necesita torch y ventanas de 12 instantes, no una fila de variables. |
| persistencia | referencia |  | 207.94 | 143.49 | 1.00 | 275.04 | 197.05 | 0.99 | 67.11 | 32.27 | – | – | 0.00 | 683.69 | 0.00 | 0.00 | – | 1.00 | Línea base: predice y(t+15) = potencia actual (f_park_kw_lag0). Sin parámetros, así que no tiene validación cruzada. Regenerada desde dataset_modelado con el mismo corte que la HU-31. |

`gap_rmse` es RMSE test − RMSE train. `skill` es 1 − RMSE test / RMSE test de la persistencia. Tabla completa en
`reports/metrics/comparativa.csv`.

## 5.2 Figuras

![Curvas reales y predichas](../../reports/figures/comparativa_curvas.png)

![RMSE y MAE en test](../../reports/figures/comparativa_barras.png)

![Residuos por modelo](../../reports/figures/comparativa_residuos.png)

## 5.3 Selección del mejor modelo

Aunque Gradient Boosting obtiene el menor RMSE global de test,
MLP presenta el menor MAE durante las rampas: 177,85 kW frente
a 184,81 kW de Gradient Boosting. Por tanto, el modelo preferido
puede depender de la importancia que se dé a los cambios rápidos
de potencia.

**Modelo elegido: modelo_2_gbm.**
- **Métricas de test.** RMSE de 115.7 kW frente a 275.0 kW de la persistencia: una mejora del 57.9%. MAE 56.0 kW, R² 0.9986 y MAE en rampas 184.8 kW.
- **Generalización.** Gap entre train y test de 35.2 kW (44 % del RMSE de train) y desviación de 15.8 kW en la validación cruzada temporal.
- **Coste.** 1 s de entrenamiento y 23 ms de predicción.
- **Facilidad de uso y dependencias.** scikit-learn (HistGradientBoostingRegressor); un .pkl de 0,48 MB que se carga con cargar_modelo (hace falta poder importar src.models.gbm); recibe una fila de 55 variables; sin GPU
- **Frente a los demás** (posición media en generalización, test y coste): modelo_2_gbm (1.00), modelo_1_mlp (2.00), modelo_3_lstm (3.00).

## 5.4 Notas sobre los datos de la comparativa

- La persistencia se regeneró desde `dataset_modelado.parquet` con el mismo corte (RMSE test igual al de la HU-31).
- La LSTM no trae validación cruzada temporal ni tiempo de predicción: su desviación en validación cruzada queda vacía y su coste cuenta solo el entrenamiento. Su RMSE de train es el del conjunto de ajuste, sin la validación.
- Las predicciones de la LSTM se pasaron al instante de la predicción (t) y se comprobó que coinciden con `y_t15`.

## 5.5 Limitación

La potencia objetivo se estima a partir de ERA5 horario interpolado
a cinco minutos. Esta interpolación puede incorporar información
de la hora siguiente, lo que limita la interpretación de los resultados
como predicción en tiempo real. Su efecto puede variar entre modelos;
no se ha demostrado que conserve su clasificación. Es necesario
validar los resultados con producción medida y datos disponibles
en el instante de predicción.