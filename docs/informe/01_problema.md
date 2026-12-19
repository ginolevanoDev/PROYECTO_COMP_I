# 1. Definición del problema (HU-25)

## 1.1 Problema

El parque eólico Vader Piet de Aruba (10 turbinas Vestas V90-3.0, 30 MW) produce una potencia que cambia mucho en pocos minutos. Para despachar la energía y avisar de rampas, el operador necesita saber **qué potencia dará el parque dentro de 15 minutos**.

**Objetivo del modelo.** Predecir la potencia del parque en el instante t + 15 minutos (`y_t15`) a partir de lo observado hasta el instante t. También se preparan los horizontes de 5, 10 y 20 minutos (`y_t5`, `y_t10`, `y_t20`), pero el horizonte principal es 15.

**Aviso.** `park_kw` no es una medida: se estima con el viento de ERA5 y la curva de la turbina. El modelo aprende, por tanto, a predecir esa estimación.

## 1.2 Métricas

| Métrica | Qué mide |
|---|---|
| **RMSE** (kW) | Error típico, penaliza los errores grandes. Es la métrica principal |
| **MAE** (kW) | Error medio absoluto |
| **R²** | Parte de la variación que explica el modelo |
| **Sesgo** (kW) | Predicción menos valor real: tendencia a sobrestimar o subestimar |
| **MAE en rampas** (kW) | Error en los momentos en que la potencia cambia rápido |
| **Skill frente a persistencia** | Cuánto mejora el modelo al método más simple: repetir la potencia actual |

**Referencia.** El modelo de persistencia es la línea base (HU-31). Un modelo solo es útil si mejora su RMSE de test, que es de unos 275 kW.

## 1.3 Cambios sobre los datos y su justificación

| Cambio | Justificación |
|---|---|
| Corrección de hora (+4 h) | La hora de las estaciones es local etiquetada como UTC. El índice UV solo cuadra con el sol (r = 0,99) con ese desfase |
| Eliminar 107.136 duplicados (421.584 → 314.448 lecturas) | Una fila por estación y fecha. Las copias que difieren se promedian |
| Anular 2 picos de visibilidad e interpolarlos | Son picos de sensor de hasta 15 minutos |
| Conservar 247 picos de visibilidad con lluvia | La lluvia los explica: son reales |
| Conservar 1.574 filas de eventos largos (`qc_event`) | Son chubascos reales de unas 4 horas, justo las rampas que el modelo debe aprender |
| Usar IQR con k = 3 | Con 1,5 se marcaban miles de rachas legítimas |
| Temperatura y presión de ERA5 | Las de las estaciones no son fiables (EDA §8) |
| No usar la radiación `ssrd`; usar `uv_index` | `ssrd` está mal desacumulada (24,79 % de valores negativos) |
| Interpolar ERA5 de 1 hora a 5 minutos | Las estaciones miden cada 5 minutos. Se interpolan las componentes `u` y `v`, no los ángulos |
| Potencia = curva Vestas V90 × 0,76 | El factor 0,76 ajusta la curva (69,9 %) al factor de capacidad real de 2025 (53,0 %): recoge estela, disponibilidad y curtailment |
| Demanda sintética (media 121 MW, pico 172 MW) | No hay serie real. Es un supuesto declarado |

Detalle de nulos y duplicados en `docs/design/informe_calidad.md`. Descripción de cada columna en `docs/design/diccionario_datos.md`.

## 1.4 Variables del modelo

El dataset de modelado (`data/processed/dataset_modelado.parquet`, HU-71) tiene **una fila por instante**: se agregan las 12 estaciones porque `park_kw` vale lo mismo en todas y, con 12 filas por instante, cada ejemplo se repetiría 12 veces. Quedan **26.185 filas** y **55 variables** `f_*`, todas calculadas solo con información hasta el instante t. La definición completa de cada una está en `docs/design/features.md`.

| Grupo | Variables |
|---|---|
| Potencia del parque | Valor en t y retardos de 5 a 60 minutos, media, desviación y rango de las últimas 15, 30 y 60 minutos, y cambio frente a 5 y 15 minutos antes (rampa en curso) |
| Viento ERA5 a 100 m | Los mismos retardos y estadísticos, cambio del viento y dirección en seno y coseno |
| Demanda (sintética) | Valor en t y retardos |
| Estaciones | Viento medio de las 12 estaciones en t y 5 minutos antes |
| Calendario | Hora local en seno y coseno, día de la semana y fin de semana |
| Radiación | UV medio de las estaciones, que sustituye a `ssrd` |

**Objetivos:** `y_t5`, `y_t10`, `y_t15` e `y_t20`. El principal es `y_t15`.

**Excluidas (fuga de información):** `ws_buje_ms`, `park_kw_curva`, `kw_por_turbina` y `rho`, porque se calculan con el mismo viento ERA5 que da `park_kw`. También se excluyen `temperature_c` y `pressure_hpa` (poco fiables), y `precipitation_mm` y `visibility_km` (casi constantes).

**Declaración:** las variables de viento ERA5 a 100 m (`f_ws100_ms_*`) son entradas del cálculo de `park_kw`. Se usan como variables del modelo y se declara aquí, como exige el aviso del ETL.

## 1.5 Esquema de validación

- **Reparto cronológico:** 80 % para entrenar (20.947 filas, del 01/04 al 12/06/2026) y 20 % para test (5.238 filas, del 12/06 al 01/07/2026). El corte está en `reports/metrics/split.json`. Entre los dos conjuntos hay un margen de 15 minutos, para que ninguna fila de entrenamiento use información del futuro.
- **Validación cruzada temporal:** `TimeSeriesSplit` con 5 bloques y un margen (`gap`) de 3 pasos.
- **El test no se usa para decidir.** Los hiperparámetros y la elección del modelo se hacen solo con entrenamiento y validación. El test se mira una vez, al final.
- **Resultados** en `reports/metrics/<modelo>.json`, con las mismas métricas para todos los modelos (HU-69), para compararlos de forma justa en la HU-36.
- **Referencia:** la persistencia da un RMSE de test de 275 kW a t+15.

## 1.6 Limitación que hay que declarar

La potencia objetivo se estima mediante ERA5 horario interpolado
a cinco minutos. Los valores intermedios pueden incorporar
información de la hora siguiente, lo que limita la interpretación
de los resultados como predicción en tiempo real.

No se ha demostrado que esta interpolación afecte por igual
a todos los modelos ni que conserve su clasificación. El error
con producción medida deberá evaluarse con datos de ese tipo.

## 1.7 Umbrales de alerta y criterio operativo

El requisito RF-13 establece una alerta cuando la potencia
predicha a 15 minutos sea inferior a 500 kW por turbina.
Este alcance figura confirmado por la profesora el 27/10/2026
en la configuración y el plan del proyecto.

Es un umbral operativo definido para el proyecto, no un valor
seleccionado para minimizar el error de los modelos. Su aplicación
debe respetar la unidad por turbina; no debe compararse directamente
con la potencia total del parque.

Como criterio complementario, RF-08 propone calcular el percentil
15 (P15) de la potencia utilizando exclusivamente datos de
entrenamiento. Esto permitiría identificar niveles bajos respecto
a la distribución histórica sin utilizar información del test.
El valor numérico, su cálculo y su validación operativa no se
acreditan en este informe y quedan pendientes de HU-29.

Estos criterios son distintos del umbral de rampas utilizado
en el análisis de errores: un cambio absoluto superior a
500 kW en la potencia total del parque entre t y t+15 minutos.
La rampa mide una variación; la alerta por turbina establece
un nivel mínimo de potencia.