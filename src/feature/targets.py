"""HU-28 (RF-07): variables objetivo a t+5, t+10, t+15 y t+20 minutos.

El objetivo principal es la potencia del parque dentro de 15 minutos (y_t15).
Las funciones trabajan sobre un DataFrame con una fila por instante, indexado
por `timestamp` en UTC (el dataset agregado de HU-71).
"""

import pandas as pd

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def objetivo_principal(cfg=None):
    """Nombre de la columna objetivo principal según config.yaml (time.horizon_min)."""
    cfg = cfg or load_config()
    return f"y_t{int(cfg['time']['horizon_min'])}"


def crear_objetivos(df, columna="park_kw", horizontes_min=(5, 10, 15, 20), freq="5min"):
    """Añade una columna y_t<h> por horizonte con el valor de `columna` h minutos después.

    Antes de desplazar se reindexa a la rejilla regular de `freq`. Así, si falta un
    instante, el objetivo queda en NaN en vez de tomar un valor de más adelante
    (con un hueco, "3 filas más abajo" ya no serían 15 minutos).

    El horizonte principal de config.yaml (time.horizon_min) se genera siempre,
    aunque no esté en `horizontes_min`.
    """
    if columna not in df.columns:
        raise KeyError(f"Falta la columna '{columna}' para crear los objetivos.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("El DataFrame debe estar indexado por timestamp (DatetimeIndex).")
    if df.index.tz is None:
        raise ValueError("El índice timestamp debe tener zona horaria (UTC).")
    if df.index.duplicated().any():
        raise ValueError("Hay instantes repetidos: se espera una fila por timestamp.")

    paso = pd.Timedelta(freq)
    principal = int(objetivo_principal()[len("y_t"):])
    horizontes = sorted(set(int(h) for h in horizontes_min) | {principal})
    for h in horizontes:
        if h <= 0 or pd.Timedelta(minutes=h) % paso != pd.Timedelta(0):
            raise ValueError(f"El horizonte {h} min no es un múltiplo positivo de {freq}.")

    salida = df.sort_index().copy()
    salida.index = salida.index.tz_convert("UTC")

    # Rejilla regular: los huecos aparecen como NaN en lugar de desaparecer.
    rejilla = pd.date_range(salida.index.min(), salida.index.max(), freq=paso)
    if not salida.index.isin(rejilla).all():
        raise ValueError(f"Hay instantes fuera de la rejilla de {freq}.")
    serie = salida[columna].reindex(rejilla)

    for h in horizontes:
        pasos = pd.Timedelta(minutes=h) // paso
        salida[f"y_t{h}"] = serie.shift(-pasos).reindex(salida.index)

    huecos = len(rejilla) - len(salida)
    log.info(
        "Objetivos %s creados sobre %d instantes (%d huecos en la rejilla de %s).",
        ", ".join(f"y_t{h}" for h in horizontes), len(salida), huecos, freq,
    )
    return salida


def eliminar_sin_objetivo(df, objetivo=None):
    """Elimina las filas sin valor en el objetivo y registra en el log cuántas son.

    Si no se indica `objetivo`, se usa el principal de config.yaml (y_t15).
    """
    objetivo = objetivo or objetivo_principal()
    if objetivo not in df.columns:
        raise KeyError(f"Falta la columna objetivo '{objetivo}': ejecuta antes crear_objetivos().")

    sin_objetivo = df[objetivo].isna()
    eliminadas = int(sin_objetivo.sum())
    log.info(
        "Eliminadas %d filas sin objetivo %s (de %d; quedan %d).",
        eliminadas, objetivo, len(df), len(df) - eliminadas,
    )
    return df.loc[~sin_objetivo].copy()
