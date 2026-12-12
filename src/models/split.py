"""HU-30 (RF-09, RD-03): división cronológica 80 % / 20 % sin fuga de información.

Funciona con el dataset por estación (dataset_5min, varias filas por instante)
y con el dataset de modelado (HU-71, una fila por instante). El corte se hace
por fechas, no por filas, y entre train y test se deja un hueco igual al
horizonte de predicción: así el objetivo y(t+15) de la última fila de train
nunca cae dentro del periodo de test. No se usa K-Fold aleatorio.

El conjunto de test solo se usa una vez, al final, para las métricas de test.
Para ajustar hiperparámetros se usa validación cruzada temporal dentro de train (HU-34).
"""

import json
from pathlib import Path

import pandas as pd


def dividir_train_test(df, proporcion_train=0.8, horizonte_min=15):
    """Divide por fechas, dejando una separación temporal entre conjuntos.

    `df` necesita una columna `timestamp`. Si tiene `station_id`, se usa como
    segundo criterio de orden.
    """
    if "timestamp" not in df.columns:
        raise KeyError("Falta la columna 'timestamp'.")

    orden = ["timestamp", "station_id"] if "station_id" in df.columns else ["timestamp"]
    datos = df.copy()
    datos["timestamp"] = pd.to_datetime(datos["timestamp"], utc=True)
    datos = datos.sort_values(orden)

    fechas = datos["timestamp"].drop_duplicates().sort_values()

    if len(fechas) < 2:
        raise ValueError("No hay suficientes fechas para dividir los datos.")

    posicion = int(len(fechas) * proporcion_train)

    if not 0 < posicion < len(fechas):
        raise ValueError("La proporción de entrenamiento no es válida.")

    fecha_corte = fechas.iloc[posicion]

    # Evita que objetivos futuros del train alcancen el periodo test.
    train = datos[
        datos["timestamp"] < fecha_corte - pd.Timedelta(minutes=horizonte_min)
    ].copy()

    test = datos[
        datos["timestamp"] >= fecha_corte
    ].copy()

    if train.empty or test.empty:
        raise ValueError("La división ha generado un conjunto vacío.")

    if train["timestamp"].max() + pd.Timedelta(minutes=horizonte_min) >= test["timestamp"].min():
        raise AssertionError("No existe separación temporal suficiente.")

    return train, test


def resumen_split(train, test, proporcion_train=0.8, horizonte_min=15):
    """Dict con la fecha de corte, las filas y el rango de fechas de cada conjunto."""
    def iso(t):
        return pd.Timestamp(t).isoformat()

    return {
        "proporcion_train": proporcion_train,
        "horizonte_min": horizonte_min,
        "fecha_corte": iso(test["timestamp"].min()),
        "filas_train": int(len(train)),
        "filas_test": int(len(test)),
        "train_inicio": iso(train["timestamp"].min()),
        "train_fin": iso(train["timestamp"].max()),
        "test_inicio": iso(test["timestamp"].min()),
        "test_fin": iso(test["timestamp"].max()),
    }


def guardar_split(resumen, ruta):
    """Guarda el resumen en JSON (reports/metrics/split.json). Todos los modelos usan este corte."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta
