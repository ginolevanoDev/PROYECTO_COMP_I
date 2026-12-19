"""HU-26 (RF-06): variables retardadas, estadísticos de ventana y diferencias.

Todas las funciones trabajan sobre un DataFrame con UNA fila por instante,
indexado por `timestamp` (UTC) en una rejilla regular de 5 minutos (el dataset
agregado de HU-71). Solo usan información hasta t: ningún valor posterior entra
en una feature, para que no haya fuga de información hacia y_t15.

Las columnas nuevas llevan el prefijo `f_`. Las funciones son puras: no leen
ficheros y devuelven una copia.
"""

import numpy as np
import pandas as pd

PASOS_LAG = (1, 2, 3, 4, 6, 9, 12)  # 5, 10, 15, 20, 30, 45 y 60 minutos
VENTANAS = (3, 6, 12)                # 15, 30 y 60 minutos


def _comprobar_indice(df):
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("El DataFrame debe estar indexado por timestamp (DatetimeIndex).")
    if df.index.duplicated().any():
        raise ValueError("Hay instantes repetidos: se espera una fila por timestamp.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("El índice debe estar ordenado cronológicamente.")
    if df.index.to_series().diff().dropna().nunique() > 1:
        raise ValueError("El índice no es una rejilla regular: reindexa a 5 min antes (huecos como NaN).")


def añadir_lags(df, columnas, pasos=PASOS_LAG, incluir_actual=True):
    """Añade f_<col>_lag<k> = valor de <col> k pasos antes (k=1 son 5 min).

    Con `incluir_actual`, añade también f_<col>_lag0 = valor en t (el que usa la
    persistencia). shift(k) con k > 0 solo mira hacia atrás.
    """
    _comprobar_indice(df)
    salida = df.copy()
    for col in columnas:
        if incluir_actual:
            salida[f"f_{col}_lag0"] = salida[col]
        for k in pasos:
            if k <= 0:
                raise ValueError("Los pasos de retardo deben ser positivos.")
            salida[f"f_{col}_lag{k}"] = salida[col].shift(k)
    return salida


def añadir_ventanas(df, columnas, ventanas=VENTANAS):
    """Media, desviación y variación (máx - mín) de las últimas n muestras, de t-n+1 a t.

    La ventana termina en t (rolling no centrado): no usa ningún valor futuro.
    Las primeras n-1 filas quedan en NaN y se eliminan al construir el dataset.
    """
    _comprobar_indice(df)
    salida = df.copy()
    for col in columnas:
        for n in ventanas:
            ventana = salida[col].rolling(n, min_periods=n)
            salida[f"f_{col}_media{n}"] = ventana.mean()
            salida[f"f_{col}_std{n}"] = ventana.std()
            salida[f"f_{col}_rango{n}"] = ventana.max() - ventana.min()
    return salida


def añadir_diferencias(df, columnas=("park_kw", "ws100_ms"), pasos=(1, 3)):
    """f_<col>_diff<k> = valor(t) - valor(t - k pasos). Indica si hay una rampa en curso."""
    _comprobar_indice(df)
    salida = df.copy()
    for col in columnas:
        for k in pasos:
            salida[f"f_{col}_diff{k}"] = salida[col] - salida[col].shift(k)
    return salida


def añadir_direccion_viento(df, u="u100", v="v100"):
    """Dirección del viento a 100 m (ERA5) codificada en seno y coseno.

    Convención meteorológica (de dónde viene el viento): dir = atan2(-u, -v).
    Con seno y coseno, 359° y 1° quedan juntos, cosa que no pasa con los grados.
    """
    salida = df.copy()
    direccion = np.arctan2(-salida[u], -salida[v])
    salida["f_wdir100_sin"] = np.sin(direccion)
    salida["f_wdir100_cos"] = np.cos(direccion)
    return salida
