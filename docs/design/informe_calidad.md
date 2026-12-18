# Informe de calidad de datos (HU-25)

Resultado de ejecutar `scripts/run_pipeline.py` sobre los datos originales.

## 1. De las lecturas brutas al dataset limpio

| Paso | Filas | Cambio |
|---|---|---|
| Lecturas brutas (`train_aruba_lecturas.json`) | 421.584 | Todas tienen estación asociada (RF-01) |
| Duplicados `(estación, fecha)` eliminados | −107.136 | 25,41 % de las lecturas. Si las copias difieren, se promedian |
| **Dataset limpio** (`data/interim/clean.parquet`) | **314.448** | 12 estaciones, del 01/04/2026 02:00 al 01/07/2026 01:35 UTC |
| Dataset de 5 minutos (`dataset_5min.parquet`) | 314.448 | Sin filas nuevas: todas son lecturas reales |

## 2. Nulos

- **Tras la limpieza no queda ningún nulo** en las 43 columnas.
- **Valores fuera de rango físico** (RF-03): no se ha anulado ninguno. Los rangos admitidos están en `config/config.yaml` (`validation_ranges`).
- **Valores anulados por IQR (k = 3)**: 2, ambos de `visibility_km`. Se interpolan, porque son rachas de hasta 3 pasos (15 minutos). No queda ningún valor sin interpolar.
- **Regularización temporal**: 0 filas creadas. La rejilla de 5 minutos de cada estación ya estaba completa.

## 3. Duplicados

- **Eliminados:** 107.136 filas duplicadas por `(estación, fecha)`.
- **Tras la limpieza:** 0 duplicados.

## 4. Valores atípicos

| Decisión | Cantidad | Motivo |
|---|---|---|
| **Anulados e interpolados** (picos de sensor, rachas de hasta 3 pasos) | 2 | Un pico tan corto es un fallo de sensor |
| **Conservados** por coincidir con lluvia | 247 picos de `visibility_km` | La lluvia los explica. 247 de los 249 picos coinciden con `precipitation_mm > 0` |
| **Conservados** por ser rachas largas (marcados en `qc_event`) | 1.574 filas | Son chubascos reales de unas 4 horas. Son las rampas que debe aprender el modelo |

Se usa **k = 3 y no 1,5** porque con 1,5 el EDA marcaba miles de rachas legítimas.

## 5. Variables poco fiables

- **`temperature_c`:** va en contrafase con el sol. Su media en las estaciones es de 29,5 °C, mientras que ERA5 da 26,8 °C.
- **`pressure_hpa`:** no baja con la altitud de la estación.
- **Decisión:** para temperatura y presión se usan las de ERA5 (`t2m_C`, `sp_hPa`).
- **`ssrd` (radiación solar):** no se incorpora. El 24,79 % de sus valores son negativos por una mala desacumulación. Se sustituye por `uv_index`.

## 6. Hora

Las marcas de las estaciones vienen en hora local etiquetada como UTC (`Z`). El EDA (§4.1) lo comprueba: el índice UV solo cuadra con el sol (r = 0,99) al sumar **+4 horas**. La limpieza aplica esa corrección una sola vez.

## 7. Limitaciones que hay que declarar

- **La potencia `park_kw` es una estimación** con ERA5 y la curva de la turbina, calibrada con un factor fijo de 0,76. No hay producción real en el periodo.
- **La demanda es sintética.** No hay serie real.
- **ERA5 es horario.** El 91,67 % de sus valores a 5 minutos son interpolaciones.
- **El periodo es corto:** 91 días, de abril a junio.
