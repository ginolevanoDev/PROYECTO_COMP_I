"""HU-27 (RF-06): variables de calendario y radiación solar.

Trabaja sobre el dataset agregado de HU-71: una fila por instante, indexado por `timestamp`
en UTC, con la columna `uv_index` ya promediada entre las 12 estaciones.
src/feature/build.py usa esta función automáticamente en lugar de su versión provisional.
"""
import numpy as np
import pandas as pd

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def añadir_temporales(df):
    """Añade f_hora_sin, f_hora_cos, f_dia_semana, f_fin_de_semana y f_uv_medio.

    - Hora local (zona de config.yaml, time.tz) en seno y coseno: así las 23:55 y las 00:00
      quedan juntas, cosa que no pasa con la hora como número de 0 a 23.
    - Día de la semana en hora local (0 = lunes) y fin de semana (1 si sábado o domingo).
    - Radiación: datos_meteo.csv (ERA5) no trae ssrd utilizable, así que se usa el UV medio de
      las estaciones, que el EDA validó contra el sol tras corregir el desfase de +4 h.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("El DataFrame debe estar indexado por timestamp con zona horaria (UTC).")
    if "uv_index" not in df.columns:
        raise KeyError("Falta la columna 'uv_index' (UV medio de las estaciones, lo agrega HU-71).")

    salida = df.copy()
    local = salida.index.tz_convert(load_config()["time"]["tz"])
    hora = local.hour + local.minute / 60
    salida["f_hora_sin"] = np.sin(2 * np.pi * hora / 24)
    salida["f_hora_cos"] = np.cos(2 * np.pi * hora / 24)
    salida["f_dia_semana"] = local.dayofweek
    salida["f_fin_de_semana"] = (local.dayofweek >= 5).astype(int)

    negativos = int((salida["uv_index"] < 0).sum())
    if negativos:
        log.warning("HU-27: %d valores de UV negativos puestos a 0.", negativos)
    salida["f_uv_medio"] = salida["uv_index"].clip(lower=0)
    return salida
