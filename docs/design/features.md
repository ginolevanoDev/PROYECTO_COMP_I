# Dataset de modelado y features (HU-26, HU-27, HU-30, HU-71)

Fichero: `data/processed/dataset_modelado.parquet`. Se genera con `python scripts/run_pipeline.py`
(tercer paso, `scripts/run_features.py`). No se versiona: está en `data/processed/`, igual que `dataset_5min.parquet`.

## Por qué una fila por instante

`dataset_5min.parquet` tiene 12 filas por instante (una por estación), pero `park_kw` es la potencia del parque y vale
lo mismo en las 12. Entrenar con ese dataset repetiría cada ejemplo 12 veces: le daría un peso artificial y llenaría
los folds de validación de filas casi idénticas. Se agrega a una fila por `timestamp`:

| Columnas del ETL | Agregación |
|---|---|
| `park_kw`, `ws100_ms`, `u100`, `v100`, `i10fg`, `demanda_kw` | Primer valor (se comprueba que son iguales en todas las estaciones) |
| `wind_speed_kmh`, `uv_index`, `humidity_pct` | Media de las 12 estaciones |

Resultado: 314.448 filas del ETL → 26.204 instantes (rejilla de 5 min sin huecos) → **26.185 filas** tras quitar las
16 primeras (sin historia suficiente para los lags de 60 min) o últimas (sin objetivo a t+20), y los 3 instantes del
hueco de 15 min entre train y test.

## Contrato (EP-07)

- `timestamp`: columna en UTC, única.
- `f_*`: 55 features, solo con información hasta t.
- `y_t5`, `y_t10`, `y_t15`, `y_t20`: potencia del parque 5, 10, 15 y 20 min después. **Objetivo principal: `y_t15`.**
- `split`: `train` (20.947 filas, 01/04 a 12/06/2026) o `test` (5.238 filas, 12/06 a 01/07/2026). Corte en
  `reports/metrics/split.json`. Es el mismo conjunto de test que usó la persistencia (HU-31).
- Contexto, **no son features** (sin prefijo `f_`): `park_kw`, `ws100_ms`, `demanda_kw`, `n_estaciones`. Útiles para
  gráficos y para el análisis de errores.

## Features

| Grupo | Columnas | Fórmula |
|---|---|---|
| Potencia (HU-26) | `f_park_kw_lag0` | potencia en t (es la predicción de la persistencia) |
| | `f_park_kw_lag{1,2,3,4,6,9,12}` | potencia 5, 10, 15, 20, 30, 45 y 60 min antes |
| | `f_park_kw_media{3,6,12}`, `_std{3,6,12}`, `_rango{3,6,12}` | media, desviación y máx − mín de las últimas 3, 6 y 12 muestras (15, 30 y 60 min), terminando en t |
| | `f_park_kw_diff1`, `f_park_kw_diff3` | potencia(t) − potencia(t − 5 min) y − potencia(t − 15 min): rampa en curso |
| Viento ERA5 a 100 m (HU-26) | `f_ws100_ms_lag{0,1,2,3,4,6,9,12}` | viento a 100 m en t y antes |
| | `f_ws100_ms_media/std/rango{3,6,12}` | igual que la potencia |
| | `f_ws100_ms_diff1`, `f_ws100_ms_diff3` | cambio del viento |
| | `f_wdir100_sin`, `f_wdir100_cos` | dirección del viento: dir = atan2(−u100, −v100), en seno y coseno |
| Demanda (HU-26) | `f_demanda_kw_lag{0,1,2,3,4,6,9,12}` | demanda (sintética) en t y antes |
| Estaciones (HU-26) | `f_ws_estaciones_media_lag0`, `_lag1` | viento medio de las 12 estaciones (km/h) en t y t − 5 min. Se incluye para comprobar que aporta poco (correlación ≈ 0 con `park_kw`, EDA y HU-35) |
| Calendario (HU-27) | `f_hora_sin`, `f_hora_cos` | hora local de Aruba (UTC−4) en seno y coseno, para que las 23 h y las 0 h queden juntas |
| | `f_dia_semana`, `f_fin_de_semana` | 0 = lunes; 1 si sábado o domingo |
| Radiación (HU-27) | `f_uv_medio` | UV medio de las estaciones. **Sustituye a `ssrd`**, que `datos_meteo.csv` no trae |

Las variables de HU-27 las calcula `src/feature/temporales.py::añadir_temporales(df) -> df`, que `src/feature/build.py`
usa automáticamente (su versión provisional ya no se ejecuta y da exactamente los mismos valores). Codificación elegida:

- **Hora en seno y coseno**, en hora local de Aruba (`time.tz` de `config.yaml`, UTC−4 todo el año). Con la hora como
  número de 0 a 23, el modelo vería las 23:55 y las 00:00 como extremos opuestos; en el círculo quedan juntas.
- **Día de la semana y fin de semana en hora local**: el sábado a las 02:00 UTC todavía es viernes en Aruba, y es el
  día local el que marca el consumo.
- **Radiación con el UV medio de las estaciones**: `ssrd` de ERA5 no es utilizable (el 24,8 % de los valores son
  negativos), y el UV sigue al sol una vez corregido el desfase de +4 h (EDA §4.1). Se recorta a 0 por si llegara
  algún valor negativo; en el dataset actual no hay ninguno.

## Variables excluidas

| Variable | Motivo |
|---|---|
| `ws_buje_ms`, `park_kw_curva`, `kw_por_turbina`, `rho` | Se calculan con el mismo viento ERA5 que da `park_kw`: usarlas sería fuga de información |
| `temperature_c`, `pressure_hpa` | Poco fiables según el EDA (temperatura en contrafase con el sol, presión que no baja con la altitud) |
| `precipitation_mm`, `visibility_km` | Casi constantes (lluvia casi siempre 0) |

## Limitación que hay que citar en el informe

`park_kw` sale de ERA5 horario interpolado linealmente a 5 min. El valor de un instante intermedio ya contiene parte de
la hora siguiente, lo que hace la serie muy suave y fácil de extrapolar. Favorece a todos los modelos por igual; no
cambia la comparación, pero los errores serían mayores con potencia medida (SCADA).

## Referencias medidas (test, t+15)

| Modelo | RMSE test (kW) |
|---|---|
| Persistencia | 275,0 (igual que HU-31) |
| Ridge con todas las features (comprobación rápida, no es un modelo entregable) | ≈ 119 |
