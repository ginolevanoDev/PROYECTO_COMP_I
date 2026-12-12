# Diccionario de datos: `dataset_5min.parquet` (HU-25)

Fichero: `data/processed/dataset_5min.parquet`, generado por `scripts/run_pipeline.py` (ETL + integración a 5 minutos).

- **Filas:** 314.448. Hay **12 filas por instante** (una por estación) y 26.204 instantes distintos.
- **Periodo:** del 01/04/2026 02:00 UTC al 01/07/2026 01:35 UTC. La rejilla de 5 minutos está completa: no falta ningún instante.
- **Estaciones:** 12 (todas activas).
- **Nulos:** ninguna de las 43 columnas tiene valores nulos.
- **Duplicados (estación, fecha):** 0.

Los rangos son los observados en este fichero, ya limpio. «Estaciones» son `data/raw/train_aruba_lecturas.json` y `data/raw/aruba_stations.json`. «ERA5» es `data/external/datos_meteo.csv` en el punto (12,5; −70,0), interpolado a 5 minutos.

## Identificación y tiempo

| Columna | Tipo | Unidad | Fuente | Rango observado | % nulos | Uso |
|---|---|---|---|---|---|---|
| `timestamp` | datetime64 (UTC) | UTC | Estaciones, con +4 h de corrección de hora local | 01/04/2026 02:00 a 01/07/2026 01:35 | 0 | Clave temporal |
| `station_id` | texto | – | Estaciones | 12 identificadores | 0 | Clave de estación |
| `name` | texto | – | Estaciones | 12 nombres (Noord, Alto Vista, Paradera…) | 0 | Descriptiva |
| `code` | texto | – | Estaciones | 12 códigos (WS-NRD-03…) | 0 | Descriptiva |
| `district` | texto | – | Estaciones | 6 distritos | 0 | Descriptiva |
| `latitude` | float | grados | Estaciones | 12,436 a 12,596 | 0 | Estática de estación |
| `longitude` | float | grados | Estaciones | −70,049 a −69,909 | 0 | Estática de estación |
| `elevation_m` | entero | m | Estaciones | 3 a 165 | 0 | Estática de estación |
| `is_active` | booleano | – | Estaciones | 100 % verdadero | 0 | Sin información (constante) |

## Sensores de las estaciones

| Columna | Tipo | Unidad | Fuente | Rango observado | % nulos | Uso |
|---|---|---|---|---|---|---|
| `temperature_c` | float | °C | Estaciones | 22,1 a 35,5 | 0 | **Poco fiable** (EDA §8): en contrafase con el sol. No usar como feature principal |
| `humidity_pct` | float | % | Estaciones | 62,3 a 98,7 | 0 | Feature |
| `wind_speed_kmh` | float | km/h | Estaciones | 12,2 a 53,4 | 0 | Feature |
| `wind_direction_deg` | float | grados | Estaciones | 15,9 a 72,5 | 0 | Feature. Es una dirección: no promediar ni interpolar como número |
| `pressure_hpa` | float | hPa | Estaciones | 999,9 a 1017,0 | 0 | **Poco fiable** (EDA §8): no baja con la altitud. No usar como feature principal |
| `precipitation_mm` | float | mm | Estaciones | 0 a 20,7 (media 0,004) | 0 | Feature. Casi siempre es 0 |
| `visibility_km` | float | km | Estaciones | 0,5 a 13,3 | 0 | Feature. Baja con la lluvia |
| `uv_index` | float | índice UV | Estaciones | 0 a 9,3 | 0 | Feature. Sustituye a la radiación `ssrd`, que no es utilizable |

## Calidad y trazabilidad

| Columna | Tipo | Unidad | Fuente | Rango observado | % nulos | Uso |
|---|---|---|---|---|---|---|
| `qc_flags` | entero | nº de variables | Limpieza (HU-19/20) | 0 a 1 | 0 | Auditoría. Cuenta las variables que se anularon en la fila |
| `qc_event` | booleano | – | Limpieza (HU-20) | 0,50 % verdadero | 0 | Marca los eventos meteorológicos reales conservados (rachas largas) |
| `lectura_observada` | booleano | – | Integración a 5 min | 100 % verdadero | 0 | Auditoría. Todas las filas son lecturas reales |
| `era5_interpolado` | booleano | – | Integración a 5 min | 91,67 % verdadero | 0 | Auditoría. ERA5 es horario: 11 de cada 12 valores son interpolados |
| `demanda_sintetica` | booleano | – | Integración | 100 % verdadero | 0 | Auditoría. La demanda es sintética |

## ERA5 interpolado a 5 minutos

| Columna | Tipo | Unidad | Fuente | Rango observado | % nulos | Uso |
|---|---|---|---|---|---|---|
| `u100` | float | m/s | ERA5 | −16,13 a −3,96 | 0 | Componente este-oeste del viento a 100 m. Entrada del cálculo de `park_kw` |
| `v100` | float | m/s | ERA5 | −4,15 a 4,50 | 0 | Componente norte-sur del viento a 100 m. Entrada del cálculo de `park_kw` |
| `u10` | float | m/s | ERA5 | −12,94 a −3,69 | 0 | Componente este-oeste a 10 m. Sirve para calcular `alpha` |
| `v10` | float | m/s | ERA5 | −3,73 a 3,64 | 0 | Componente norte-sur a 10 m. Sirve para calcular `alpha` |
| `t2m_C` | float | °C | ERA5 | 24,60 a 27,74 | 0 | Temperatura a 2 m. Preferible a la de las estaciones |
| `sp_hPa` | float | hPa | ERA5 | 1006,84 a 1016,74 | 0 | Presión en superficie. Preferible a la de las estaciones |
| `i10fg` | float | m/s | ERA5 | 4,71 a 17,58 | 0 | Racha máxima a 10 m |
| `t2m_c` | float | °C | Copia de `t2m_C` | 24,60 a 27,74 | 0 | **Duplicada** de `t2m_C`: usar solo una |
| `sp_hpa` | float | hPa | Copia de `sp_hPa` | 1006,84 a 1016,74 | 0 | **Duplicada** de `sp_hPa`: usar solo una |
| `ws100_ms` | float | m/s | √(u100² + v100²) | 3,97 a 16,14 | 0 | Velocidad del viento a 100 m. Entrada del cálculo de `park_kw` |
| `viento_100m_ms` | float | m/s | Copia de `ws100_ms` | 3,97 a 16,14 | 0 | **Duplicada** de `ws100_ms`: usar solo una |
| `alpha` | float | – | ln(ws100/ws10)/ln(10), recortado a [0; 0,5] | 0,030 a 0,162 | 0 | Exponente de cizalladura. Entrada del cálculo de `park_kw` |

## Potencia del parque y demanda

| Columna | Tipo | Unidad | Fuente | Rango observado | % nulos | Uso |
|---|---|---|---|---|---|---|
| `ws_buje_ms` | float | m/s | `ws100_ms` llevado a 80 m con `alpha` | 3,94 a 15,78 | 0 | **Fuga de información** (HU-24): no usar como feature |
| `rho` | float | kg/m³ | Densidad del aire con `t2m_c` y `sp_hpa` | 1,168 a 1,184 | 0 | **Fuga de información**: no usar como feature |
| `park_kw_curva` | float | kW | Curva Vestas V90 × 10 turbinas, sin calibrar | 0 a 29.978 | 0 | **Fuga de información**: no usar como feature |
| `park_kw` | float | kW | `park_kw_curva` × 0,76 | 0 a 22.783 | 0 | **Variable objetivo.** Es una **estimación** con ERA5, no una medida real |
| `kw_por_turbina` | float | kW | `park_kw` / 10 | 0 a 2.278 | 0 | **Fuga de información**. Es la que compara la alerta de RF-13 con 500 kW |
| `demanda_kw` | float | kW | Perfil **sintético** (media 121.000, pico 172.000) | 70.198 a 172.000 | 0 | Auxiliar. No es una medida real |

## Calendario local (Aruba, UTC−4)

| Columna | Tipo | Unidad | Fuente | Rango observado | % nulos | Uso |
|---|---|---|---|---|---|---|
| `hora_local` | entero | hora | De `timestamp` | 0 a 23 | 0 | Feature |
| `dia_semana_local` | entero | 0 = lunes | De `timestamp` | 0 a 6 | 0 | Feature |
| `mes_local` | entero | mes | De `timestamp` | 3 a 6 | 0 | Feature. El 3 aparece porque el 01/04 02:00 UTC es el 31/03 en hora local |

## Avisos para quien modele

1. **`park_kw` no es una medida.** Se calcula con el viento de ERA5. Un modelo que reciba como entrada las variables de ese cálculo (`ws100_ms`, `u100`, `v100`, `alpha`, `t2m`, `sp`) parte con ventaja. Si se usan, hay que declararlo en el informe.
2. **El dataset tiene 12 filas por instante.** El contrato de EP-07 (`dataset_modelado.parquet`) pide **una fila por instante**, así que el dataset de modelado tiene que agregar las estaciones.
3. **Hay tres pares de columnas idénticas** (`t2m_C`/`t2m_c`, `sp_hPa`/`sp_hpa`, `ws100_ms`/`viento_100m_ms`).
4. **Los datos cubren solo abril a junio de 2026** (91 días).
