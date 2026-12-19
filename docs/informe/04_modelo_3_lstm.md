# 4. Modelo 3: red recurrente LSTM

## 4.1 Objetivo y arquitectura

Se desarrolló un modelo recurrente LSTM con PyTorch para predecir
la potencia estimada del parque a 15 minutos. El modelo procesa
secuencias de 12 observaciones consecutivas, con una frecuencia
de cinco minutos.

La arquitectura seleccionada utiliza una capa LSTM de 32 unidades.
La ventana incorpora información temporal anterior al instante
de emisión de la predicción.

Este modelo se incorpora como alternativa adicional a MLP y
Gradient Boosting. Su implementación corresponde a HU-70.

Las seis variables de entrada son:

| Variable | Descripción |
|---|---|
| `park_kw` | Potencia estimada del parque |
| `ws100_ms` | Velocidad del viento a 100 metros |
| `u100` | Componente zonal del viento a 100 metros |
| `v100` | Componente meridional del viento a 100 metros |
| `hora_sin` | Codificación mediante seno de la hora local |
| `hora_cos` | Codificación mediante coseno de la hora local |

Cada entrada tiene dimensiones `(12, 6)`: doce instantes y seis
variables. Los doce registros abarcan desde t−55 minutos hasta t.
El objetivo es la potencia estimada en t+15 minutos.

La salida del último paso de la LSTM pasa por una capa lineal
de 32 entradas y una salida. El modelo predice directamente
la potencia futura.

Aunque el constructor recibe `dropout=0.2`, el código desactiva
el dropout interno cuando solo hay una capa LSTM, como ocurre
en la configuración final.


## 4.2 División temporal y entrenamiento

Se respetaron los límites temporales oficiales definidos en
`reports/metrics/split.json`.

Dentro del periodo de entrenamiento se reservó el tramo final
para validación. El inicio de validación fue el 1 de junio de 2026
a las 22:40 UTC. Se excluyeron del ajuste las muestras cuyo
objetivo a 15 minutos alcanzaba o superaba ese inicio.

La distribución final fue:

| Subconjunto | Muestras |
|---|---:|
| Ajuste | 17.801 |
| Validación | 3.143 |
| Test | 5.238 |

Se utilizó una tasa de aprendizaje de 0,001, lotes de 128 muestras,
un máximo de 100 épocas y parada temprana con paciencia de
10 épocas.

Los mejores pesos se seleccionaron mediante validación en la
época 75. El historial contiene 85 épocas ejecutadas. El tiempo
de entrenamiento registrado fue de 118,30 segundos; este valor
depende del equipo y del entorno de ejecución.

El conjunto de test no se utilizó para entrenar ni seleccionar
la época. La validación fue temporal simple, por lo que sus
resultados no equivalen a una validación cruzada de cinco
particiones.

Se aplicó `StandardScaler` tanto a las entradas como al objetivo.
Ambos escaladores se ajustaron exclusivamente con las muestras
de ajuste y se reutilizaron para validación y test. Las predicciones
se transformaron de nuevo a kW antes de calcular las métricas.

El entrenamiento empleó Adam, pérdida MSE sobre el objetivo
estandarizado y `weight_decay=0.00001`. El planificador
`ReduceLROnPlateau` redujo la tasa de aprendizaje a la mitad
tras cuatro épocas sin mejora según su criterio.

Se fijaron semillas de NumPy y PyTorch a 42. Las secuencias
de ajuste se barajaron por lotes, conservando el orden temporal
dentro de cada ventana y la separación entre subconjuntos.

Las curvas de aprendizaje representan MSE en escala estandarizada,
mientras que la tabla de resultados presenta errores en kW.

![Curvas de aprendizaje de LSTM](../../reports/figures/lstm/01_curvas_aprendizaje.png)

## 4.3 Resultados

Los valores siguientes proceden de
`reports/metrics/lstm_final.json`.

| Subconjunto o referencia | RMSE (kW) | MAE (kW) | R² |
|---|---:|---:|---:|
| LSTM: ajuste | 109,55 | 66,89 | 0,999720 |
| LSTM: validación | 144,75 | 96,12 | 0,998647 |
| LSTM: test | 156,41 | 101,21 | 0,997409 |
| Persistencia: test | 275,04 | 197,05 | 0,991989 |

La persistencia predice que la potencia dentro de 15 minutos será
igual a la última potencia conocida.

El skill se calcula como:

`skill = 1 − RMSE_LSTM / RMSE_persistencia`

En test se obtuvo un skill de 0,4313, equivalente a una reducción
del RMSE del 43,13 % frente a persistencia.

![Serie temporal de referencia y predicciones en test](../../reports/figures/lstm/02_serie_temporal_test.png)

![Potencia de referencia frente a predicción LSTM](../../reports/figures/lstm/03_real_vs_predicho.png)

## 4.4 Generalización y limitaciones

El RMSE aumenta de 109,55 kW en ajuste a 156,41 kW en test.
La diferencia es de 46,86 kW, aproximadamente un 42,77 % respecto
al error de ajuste.

Esta brecha indica una pérdida de rendimiento fuera del periodo
de ajuste, pero no demuestra por sí sola sobreajuste: también
pueden cambiar las condiciones entre periodos.

El RMSE de ajuste corresponde únicamente a las 17.801 muestras
utilizadas para entrenar, sin incluir la validación. Esta
diferencia de protocolo debe considerarse al comparar el gap
con otros modelos.

La potencia objetivo es estimada, no una medición de producción.
Además, el uso de ERA5 horario interpolado puede incorporar
información de la hora siguiente. Por ello, las métricas no
demuestran directamente el rendimiento que se obtendría en
una aplicación de predicción en tiempo real.

La comparación con MLP y Gradient Boosting se desarrolla en
la sección 5, y el análisis detallado de errores en la sección 6.

![Residuos del modelo LSTM](../../reports/figures/lstm/04_residuos.png)

## 4.5 Exportación y alineación de predicciones

El modelo se guarda en `models/lstm_final.pkl` como un objeto
`PredictorLSTM`. El script de evaluación incluye una comprobación
de carga que compara las predicciones de diez muestras con
las obtenidas antes de guardar el modelo.

Las predicciones se exportan a
`reports/predictions/lstm_test_predictions.csv`. La columna
`timestamp_objetivo` representa el instante del objetivo,
15 minutos después de la emisión.

Para comparar estas predicciones con archivos indexados por
el instante de emisión, debe restarse ese horizonte de
15 minutos. La alineación utilizada en las secciones 5 y 6
comprueba que los objetivos corresponden a los mismos instantes.

