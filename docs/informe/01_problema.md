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

La lista de variables (`f_*`) la define la HU-71, en `docs/design/features.md`, y se escribirá aquí cuando esté publicada.

**Variables que no deben usarse como entrada** (fuga de información, porque se calculan con el mismo método que el objetivo): `ws_buje_ms`, `rho`, `park_kw_curva` y `kw_por_turbina`. Si se usan `ws100_ms`, `u100`, `v100`, `alpha`, `t2m` o `sp`, hay que declararlo.

## 1.5 Esquema de validación

- **Reparto cronológico:** 80 % para entrenar y 20 % para test (`dividir_train_test` en `src/models/split.py`). Nunca se mezclan los datos al azar.
- **Validación cruzada temporal:** `TimeSeriesSplit` con 5 bloques y un margen (`gap`) de 3 pasos, para que ninguna fila de validación use información del futuro de la de entrenamiento.
- **El test no se usa para decidir.** Los hiperparámetros y la elección del modelo se hacen solo con entrenamiento y validación. El test se mira una vez, al final.
- **Resultados** en `reports/metrics/<modelo>.json`, con las mismas métricas para todos los modelos (HU-69), para poder compararlos de forma justa en la HU-36.
