"""HU-71 (RF-06, RF-07, RF-09): dataset de modelado con UNA fila por instante.

`dataset_5min.parquet` (ETL) tiene una fila por estación y por instante, pero el
objetivo `park_kw` es la potencia del parque: es el mismo valor en las 12 filas
de cada instante. Entrenar sobre ese dataset repetiría cada ejemplo 12 veces
(peso artificial y folds de validación con filas casi idénticas), así que se
agrega a una fila por `timestamp`:

- Variables del parque y de ERA5 (iguales en todas las estaciones): primer valor,
  comprobando que de verdad son iguales.
- Lecturas de las estaciones (viento, UV, humedad): media de las 12 estaciones.

Después se añaden las features (HU-26 y HU-27), los objetivos (HU-28) y la
columna `split` (HU-30). Contrato (EP-07): columna `timestamp` en UTC, features
`f_*`, objetivos `y_t5`, `y_t10`, `y_t15`, `y_t20` y columna `split`.

Se excluyen a propósito, por ser fuga de información o poco fiables:
`ws_buje_ms`, `park_kw_curva`, `kw_por_turbina` y `rho` (se calculan del mismo
viento que da `park_kw`), y `temperature_c` y `pressure_hpa` (poco fiables según el EDA).
"""

import numpy as np
import pandas as pd

from src.feature import lag_features as lf
from src.feature.targets import crear_objetivos
from src.models.split import dividir_train_test, resumen_split
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)

COLUMNAS_UNICAS = ["park_kw", "ws100_ms", "u100", "v100", "i10fg", "demanda_kw"]
COLUMNAS_MEDIA = {"wind_speed_kmh": "ws_estaciones_kmh", "uv_index": "uv_index", "humidity_pct": "humidity_pct"}
OBJETIVOS = ["y_t5", "y_t10", "y_t15", "y_t20"]
PROHIBIDAS = ["ws_buje_ms", "park_kw_curva", "kw_por_turbina", "rho"]
FREQ = "5min"


def agregar_por_instante(df, freq=FREQ):
    """Pasa de una fila por estación e instante a una fila por instante, en rejilla regular.

    Los instantes que falten en la rejilla quedan como filas NaN (no se inventan valores).
    """
    faltan = [c for c in ["timestamp", *COLUMNAS_UNICAS, *COLUMNAS_MEDIA] if c not in df.columns]
    if faltan:
        raise KeyError(f"Faltan columnas en el dataset del ETL: {', '.join(faltan)}")

    datos = df.copy()
    datos["timestamp"] = pd.to_datetime(datos["timestamp"], utc=True)
    grupos = datos.groupby("timestamp")

    distintos = grupos[COLUMNAS_UNICAS].nunique(dropna=True).max()
    if (distintos > 1).any():
        raise ValueError(
            "Estas columnas deberían ser iguales en todas las estaciones de un instante: "
            + ", ".join(distintos[distintos > 1].index)
        )

    agregado = pd.concat(
        [grupos[COLUMNAS_UNICAS].first(),
         grupos[list(COLUMNAS_MEDIA)].mean().rename(columns=COLUMNAS_MEDIA),
         grupos.size().rename("n_estaciones")],
        axis=1,
    ).sort_index()

    rejilla = pd.date_range(agregado.index.min(), agregado.index.max(), freq=freq, name="timestamp")
    huecos = len(rejilla) - len(agregado)
    agregado = agregado.reindex(rejilla)
    log.info("HU-71: %d filas del ETL -> %d instantes (%d huecos en la rejilla de %s)",
             len(df), len(agregado), huecos, freq)
    return agregado


def _temporales_provisional(df):
    """Versión provisional de HU-27 mientras no esté src/feature/temporales.py (Iván).

    Misma firma y mismas columnas que pide la tarjeta HU-27.
    """
    salida = df.copy()
    local = salida.index.tz_convert("America/Aruba")
    hora = local.hour + local.minute / 60
    salida["f_hora_sin"] = np.sin(2 * np.pi * hora / 24)
    salida["f_hora_cos"] = np.cos(2 * np.pi * hora / 24)
    salida["f_dia_semana"] = local.dayofweek
    salida["f_fin_de_semana"] = (local.dayofweek >= 5).astype(int)
    # ERA5 (datos_meteo.csv) no trae ssrd: el UV medio de las estaciones es el proxy de radiación.
    salida["f_uv_medio"] = salida["uv_index"]
    return salida


def añadir_temporales(df):
    """Usa la implementación de HU-27 si ya está en el repositorio; si no, la provisional."""
    try:
        from src.feature.temporales import añadir_temporales as hu27
    except ImportError:
        log.warning("HU-27 aún no está en el repositorio: se usan las variables temporales provisionales.")
        return _temporales_provisional(df)
    return hu27(df)


def añadir_features(agregado):
    """Aplica HU-26 y HU-27 sobre el dataset agregado."""
    datos = agregado.rename(columns={"ws_estaciones_kmh": "ws_estaciones_media"})
    datos = lf.añadir_lags(datos, ["park_kw", "ws100_ms", "demanda_kw"])
    datos = lf.añadir_lags(datos, ["ws_estaciones_media"], pasos=(1,))
    datos = lf.añadir_ventanas(datos, ["park_kw", "ws100_ms"])
    datos = lf.añadir_diferencias(datos)
    datos = lf.añadir_direccion_viento(datos)
    datos = añadir_temporales(datos)
    return datos


def construir_dataset_modelado(cfg=None, df=None):
    """Devuelve (dataset, resumen_del_split).

    Si no se pasa `df`, lee data/processed/dataset_5min.parquet.
    """
    cfg = cfg or load_config()
    horizonte = int(cfg["time"]["horizon_min"])
    if df is None:
        df = pd.read_parquet(cfg["paths"]["processed"] / "dataset_5min.parquet")

    datos = añadir_features(agregar_por_instante(df))
    datos = crear_objetivos(datos, columna="park_kw", horizontes_min=(5, 10, 15, 20))

    features = sorted(c for c in datos.columns if c.startswith("f_"))
    antes = len(datos)
    datos = datos.dropna(subset=features + OBJETIVOS)
    log.info("HU-71: eliminadas %d filas sin historia suficiente (lags/ventanas) o sin objetivo; quedan %d",
             antes - len(datos), len(datos))

    datos = datos.reset_index()
    train, test = dividir_train_test(datos, proporcion_train=cfg.get("split", {}).get("train_frac", 0.8),
                                     horizonte_min=horizonte)
    datos["split"] = None
    datos.loc[datos["timestamp"].isin(train["timestamp"]), "split"] = "train"
    datos.loc[datos["timestamp"].isin(test["timestamp"]), "split"] = "test"
    hueco = datos["split"].isna().sum()
    datos = datos.dropna(subset=["split"])
    log.info("HU-71: train %d, test %d (%d filas del hueco de %d min entre ambos, descartadas)",
             len(train), len(test), hueco, horizonte)

    # Contexto útil para los gráficos (no son features: sin prefijo f_).
    contexto = ["park_kw", "ws100_ms", "demanda_kw", "n_estaciones"]
    columnas = ["timestamp", *contexto, *features, *OBJETIVOS, "split"]
    datos = datos[columnas].reset_index(drop=True)

    usadas = set(features) | set(contexto)
    if any(p in usadas or f"f_{p}" in usadas for p in PROHIBIDAS):
        raise AssertionError("El dataset de modelado contiene variables prohibidas por fuga de información.")
    return datos, resumen_split(train, test, horizonte_min=horizonte)
