# 6. Análisis de errores y limitaciones

## 6.1 Procedimiento

Se analizaron las predicciones guardadas de MLP, Gradient Boosting
y LSTM, junto con la referencia de persistencia, sin entrenar modelos.

La comparación utiliza los mismos 5.238 instantes de test.
Las fechas se alinearon por instante de emisión de la predicción.
En LSTM se restaron 15 minutos al timestamp del objetivo.

Se comprobó la correspondencia de los objetivos. La diferencia
máxima entre LSTM y el dataset de referencia fue de aproximadamente
0,00184 kW, compatible con la precisión numérica.

El residuo se define como potencia predicha menos potencia de
referencia. La hora local corresponde a America/Aruba.
El viento utilizado es el disponible en el instante de emisión.

El notebook lee los archivos de reports/predictions/ y los JSON
de reports/metrics/. El contexto meteorológico se preparó previamente
a partir del dataset de modelado.

## 6.2 Errores por hora y velocidad del viento

Se calculó el MAE por hora local y por tramos de viento:
menos de 7, de 7 a menos de 10, de 10 a 13 y más de 13 m/s.

MLP y Gradient Boosting presentan errores próximos, con diferencias
según la hora. Persistencia muestra errores mayores en las horas
representadas. Se observan aumentos del error alrededor de las
05:00 y las 10:00 locales.

En los tramos representados, el error es menor por encima de
13 m/s. Esta asociación no demuestra una causa física ni permite
generalizar a condiciones no presentes en test.

Los resultados deben interpretarse junto con el número de
observaciones de cada tramo. Un tramo vacío no permite evaluar
el comportamiento del modelo.

![MAE por hora local y viento](../../reports/figures/hu37/01_error_hora_y_viento.png)

Figura 1. MAE por hora local de emisión y velocidad del viento.

## 6.3 Errores durante rampas

Se define una rampa como un cambio absoluto de potencia estimada
superior a 500 kW entre t y t+15 minutos. Este umbral corresponde
al análisis de cambios del parque y no debe confundirse con
un umbral de alerta por turbina.

Se identificaron 387 instantes de test con rampas.

| Modelo | MAE en rampas (kW) | RMSE en rampas (kW) | MAE sin rampas (kW) |
|---|---:|---:|---:|
| MLP | 177,85 | 271,00 | 52,32 |
| Gradient Boosting | 184,81 | 272,24 | 45,68 |
| LSTM | 264,99 | 344,79 | 88,14 |
| Persistencia | 683,69 | 704,28 | 158,23 |

Todos los modelos presentan mayor error durante rampas.
MLP obtiene el menor MAE y RMSE en estos instantes, aunque
Gradient Boosting tiene menor error global en test.
Los tres modelos entrenados mejoran a persistencia en rampas.

Los 387 instantes no representan necesariamente 387 episodios
independientes, ya que las ventanas de 15 minutos pueden solaparse.

![Errores durante rampas](../../reports/figures/hu37/02_error_rampas.png)

Figura 2. MAE con rampas y sin rampas.

## 6.4 Potencia de referencia frente a predicción

Los gráficos muestran mayor concentración alrededor de la diagonal
en MLP y Gradient Boosting. Persistencia presenta mayor dispersión.

La proximidad a la diagonal indica menor error, pero las métricas
son necesarias para cuantificar las diferencias.

![Referencia y predicción](../../reports/figures/hu37/03_referencia_vs_prediccion.png)

Figura 3. Potencia estimada de referencia frente a potencia predicha.

## 6.5 Relación temporal de los residuos

Se calculó la correlación de Pearson entre los residuos de cada
modelo y los de persistencia, con desplazamientos entre −30 y
30 minutos.

Se comparó el residuo del modelo en t con el de persistencia
en t−k. La máxima correlación absoluta apareció en k = −5 minutos:

| Modelo | Correlación | Desplazamiento |
|---|---:|---:|
| MLP | 0,530 | −5 min |
| Gradient Boosting | 0,585 | −5 min |
| LSTM | 0,658 | −5 min |

Por tanto, el máximo relaciona errores del modelo en t con errores
de persistencia en t+5 minutos. No demuestra que los modelos copien
persistencia con retraso ni establece una relación causal.

Las series están autocorrelacionadas y sus objetivos futuros se
solapan. Este análisis se interpreta como exploratorio.

![Correlación temporal de residuos](../../reports/figures/hu37/04_correlacion_residuos.png)

Figura 4. Correlación de residuos frente a persistencia desplazada.

## 6.6 Episodios de mayor error compartido

Se seleccionaron diez instantes priorizando el menor error absoluto
entre los tres modelos entrenados. Así se identifican momentos
difíciles incluso para el modelo con menor error en cada instante.

Se exigió una separación mínima de 60 minutos entre selecciones.
Este criterio identifica instantes representativos, no delimita
la duración completa de cada episodio.

La tabla con fechas UTC y locales, viento, potencia, cambios y
errores se conserva en:

reports/metrics/hu37/top10_episodios.csv

Los diez instantes seleccionados coinciden con el minuto 00.
Ocho superan el umbral de rampa de 500 kW.

Esta concentración en límites horarios motiva investigar el efecto
de la resolución horaria y la interpolación de ERA5. No permite
atribuir los errores a la interpolación ni a frentes meteorológicos
sin comprobaciones adicionales.

## 6.7 Generalización, sobreajuste e infraajuste

| Modelo | RMSE train | RMSE CV | Desviación CV | RMSE validación | RMSE test |
|---|---:|---:|---:|---:|---:|
| MLP | 82,41 | 91,04 | 16,02 | No aplica | 118,97 |
| Gradient Boosting | 80,57 | 86,63 | 15,82 | No aplica | 115,74 |
| LSTM | 109,55 | No aplica | No aplica | 144,75 | 156,41 |

Los valores se expresan en kW. El RMSE de entrenamiento de LSTM
corresponde a su subconjunto de ajuste; su validación no equivale
a la media de cinco particiones utilizada por MLP y GBM.

| Modelo | Gap test−train (kW) | Diagnóstico |
|---|---:|---|
| MLP | 36,57 | Brecha de generalización; no demuestra por sí sola sobreajuste. |
| Gradient Boosting | 35,17 | Menor RMSE global de test; también presenta brecha de generalización. |
| LSTM | 46,86 | Mayor error absoluto; pueden influir las entradas, el ajuste y el cambio temporal. |

El aumento relativo de RMSE es del 44,37 % para MLP,
43,65 % para GBM y 42,77 % para LSTM.

El empeoramiento en test puede ser compatible con sobreajuste,
pero también con condiciones diferentes entre periodos.
No se confirma sobreajuste ni infraajuste exclusivamente con
estas diferencias.

LSTM mejora a persistencia, por lo que su mayor error respecto
a MLP y GBM no basta para concluir que presenta infraajuste.

## 6.8 Limitaciones

- La potencia objetivo es estimada mediante meteorología y curvas
  de aerogeneradores; no corresponde a producción medida.
- La estimación no reproduce completamente efectos de estela,
  averías, mantenimiento ni disponibilidad real del parque.
- ERA5 horario se interpola a cinco minutos. Los valores intermedios
  pueden incorporar información de la hora siguiente, lo que
  compromete su interpretación como datos disponibles en tiempo real.
  El beneficio puede ser distinto para cada modelo.
- La ventana analizada cubre aproximadamente abril–junio de 2026,
  con su extremo temporal próximo al inicio de julio. No permite
  evaluar la estacionalidad anual.
- La demanda utilizada es sintética y no demuestra capacidad
  predictiva sobre demanda eléctrica observada.
- La contribución independiente de las estaciones no queda
  cuantificada con este análisis. Requiere una comparación específica
  con y sin sus variables.
- Los modelos tienen distintas entradas y procedimientos de ajuste.
  Sus diferencias no pueden atribuirse únicamente a la arquitectura.
- El análisis posterior de test describe los resultados finales.
  Si se utiliza para cambiar modelos, será necesaria una evaluación
  futura independiente.

## 6.9 Conclusión

Gradient Boosting presenta el menor error global de test,
mientras MLP obtiene los mejores resultados durante las rampas
definidas. LSTM y los otros dos modelos mejoran a persistencia.

Los errores compartidos se concentran en determinados cambios
temporales y límites horarios, cuya causa requiere investigación.

Los resultados describen la predicción de potencia estimada
en el periodo analizado y no validan todavía un sistema operativo
de predicción de producción eléctrica real.


## 6.10 Reproducción del análisis

Con las dependencias instaladas, el dataset de modelado y las
predicciones originales disponibles, ejecutar desde la raíz:

```bash
python scripts/preparar_analisis_errores.py
```

Después abrir `notebooks/analisis_errores.ipynb`, seleccionar
el entorno del proyecto y ejecutar Restart → Run All.

El script prepara el contexto y normaliza las predicciones LSTM.
El notebook utiliza únicamente los Parquet de reports/predictions/
y los JSON de reports/metrics/, sin entrenar modelos.

Las figuras se guardan en reports/figures/hu37/ y las tablas
en reports/metrics/hu37/.

La preparación se comprobó con Python 3.13.7.