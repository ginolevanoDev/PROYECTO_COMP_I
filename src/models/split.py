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
from sklearn.model_selection import TimeSeriesSplit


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


# --- HU-34 (RD-03, RNF-02): validación cruzada temporal para ajustar hiperparámetros ---
# Todo esto trabaja solo con la parte de train. El test no se usa para decidir nada.

def datos_train(df):
    """Filas de train del dataset de modelado (columna `split`), en orden cronológico.

    Devuelve un índice 0..n-1 para que los folds de `cv_temporal` sean posiciones en el tiempo.
    """
    if "split" not in df.columns:
        raise KeyError("Falta la columna 'split': usa dataset_modelado.parquet (HU-71).")
    train = df[df["split"] == "train"].copy()
    if train.empty:
        raise ValueError("No hay filas de train.")
    train["timestamp"] = pd.to_datetime(train["timestamp"], utc=True)
    return train.sort_values("timestamp").reset_index(drop=True)


def cv_temporal(n_splits=5, gap=3):
    """Validación cruzada temporal común a todos los modelos: TimeSeriesSplit(n_splits, gap).

    Se pasa como `cv=` a GridSearchCV o RandomizedSearchCV. Cada fold valida siempre
    con fechas posteriores a las de entrenamiento, y `gap=3` deja 3 instantes (15 min)
    sin usar entre ambos, para que el objetivo y(t+15) de la última fila de
    entrenamiento no caiga dentro de la validación. Requiere filas en orden
    cronológico y una por instante (ver `datos_train`).
    """
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


def validacion_final(df_train, frac=0.15, horizonte_min=15):
    """Separa el último `frac` de train (en orden temporal) como validación.

    Para modelos con parada temprana propia (LSTM). Entre ajuste y validación se deja
    el mismo hueco que entre train y test. Devuelve (ajuste, validacion).
    """
    if not 0 < frac < 1:
        raise ValueError("frac debe estar entre 0 y 1.")
    ajuste, validacion = dividir_train_test(df_train, proporcion_train=1 - frac, horizonte_min=horizonte_min)
    return ajuste.reset_index(drop=True), validacion.reset_index(drop=True)


def describir_folds(df_train, cv=None, ruta=None):
    """Rango de fechas y tamaño de cada fold de la validación cruzada, para el informe.

    Si se indica `ruta` (reports/metrics/cv_folds.json), lo guarda en JSON.
    """
    cv = cv or cv_temporal()
    fechas = pd.to_datetime(df_train["timestamp"], utc=True).reset_index(drop=True)
    if not fechas.is_monotonic_increasing:
        raise ValueError("df_train debe estar en orden cronológico (usa datos_train).")

    folds = []
    for i, (idx_ajuste, idx_val) in enumerate(cv.split(fechas), start=1):
        fin_ajuste, ini_val = fechas.iloc[idx_ajuste[-1]], fechas.iloc[idx_val[0]]
        folds.append({
            "fold": i,
            "filas_ajuste": int(len(idx_ajuste)),
            "filas_validacion": int(len(idx_val)),
            "ajuste_inicio": fechas.iloc[idx_ajuste[0]].isoformat(),
            "ajuste_fin": fin_ajuste.isoformat(),
            "validacion_inicio": ini_val.isoformat(),
            "validacion_fin": fechas.iloc[idx_val[-1]].isoformat(),
            "hueco_min": (ini_val - fin_ajuste).total_seconds() / 60,
        })

    if ruta is not None:
        resumen = {"metodo": type(cv).__name__, "n_splits": cv.get_n_splits(), "gap": getattr(cv, "gap", None),
                   "folds": folds}
        guardar_split(resumen, ruta)
    return folds
