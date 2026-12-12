"""HU-69 (RF-11): métricas, gráficos y ficheros de resultados comunes a todos los modelos.

Cumple los contratos 3 (métricas) y 4 (predicciones) de EP-07.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger(__name__)

TZ_LOCAL = "America/Aruba"
CLAVES_JSON = ["modelo", "tipo", "hiperparametros", "train", "test", "cv", "skill_vs_persistencia",
               "tiempo_entrenamiento_s", "tiempo_prediccion_ms", "n_features", "observaciones"]
CLAVES_SPLIT = ["rmse", "mae", "r2", "mae_rampas"]


def _vectores(*series):
    vectores = [np.asarray(s, dtype=float).ravel() for s in series]
    if len({len(v) for v in vectores}) != 1 or len(vectores[0]) == 0:
        raise ValueError("Las series deben tener la misma longitud y no estar vacías.")
    if not all(np.isfinite(v).all() for v in vectores):
        raise ValueError("Hay valores nulos o infinitos: elimina esas filas antes de evaluar.")
    return vectores


def metricas(y_true, y_pred, y_actual=None, umbral_rampa_kw=500):
    """Devuelve rmse, mae, r2, sesgo (media de predicho - real) y mae_rampas.

    Una rampa es |y(t+15) - y(t)| > umbral_rampa_kw. `y_actual` es y(t);
    sin él (o sin rampas) mae_rampas es None.
    """
    y, p = _vectores(y_true, y_pred)
    error = p - y
    total = float(np.sum((y - y.mean()) ** 2))
    mae_rampas = None
    if y_actual is not None:
        _, actual = _vectores(y, y_actual)
        rampas = np.abs(y - actual) > umbral_rampa_kw
        if rampas.any():
            mae_rampas = float(np.mean(np.abs(error[rampas])))
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1 - np.sum(error ** 2) / total) if total > 0 else None,
        "sesgo": float(np.mean(error)),
        "mae_rampas": mae_rampas,
    }


def skill(rmse_modelo, rmse_persistencia):
    """1 - rmse_modelo / rmse_persistencia. Positivo = mejora a la persistencia."""
    if rmse_persistencia <= 0:
        raise ValueError("El RMSE de persistencia debe ser positivo.")
    return float(1 - rmse_modelo / rmse_persistencia)


def graficos_regresion(y_true, y_pred, nombre, carpeta="reports/figures", ws100=None):
    """Guarda los gráficos comunes como <carpeta>/<nombre>_<grafico>.png y devuelve sus rutas.

    `y_true` debe ser una Series indexada por timestamp (UTC). `ws100` (viento a
    100 m, mismo orden) es necesario para el sexto gráfico.
    """
    if not isinstance(y_true, pd.Series) or not isinstance(y_true.index, pd.DatetimeIndex):
        raise TypeError("y_true debe ser una Series con índice de fechas (timestamp).")
    y, p = _vectores(y_true, y_pred)
    t = y_true.index if y_true.index.tz else y_true.index.tz_localize("UTC")
    datos = pd.DataFrame({"y": y, "p": p, "r": p - y}, index=t)
    if ws100 is not None:
        datos["ws100"] = _vectores(y, ws100)[1]
    datos = datos.sort_index()
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = []

    def guardar(fig, ax, grafico, titulo, xlabel, ylabel):
        ax.set(title=f"{nombre}: {titulo}", xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        ruta = carpeta / f"{nombre}_{grafico}.png"
        fig.savefig(ruta, dpi=150)
        plt.close(fig)
        rutas.append(ruta)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(datos["y"], datos["p"], s=5, alpha=0.3)
    ax.axline((datos["y"].mean(), datos["y"].mean()), slope=1, color="black", linewidth=1)
    guardar(fig, ax, "1_real_vs_predicho", "real frente a predicho", "Real (kW)", "Predicho (kW)")

    tres_dias = datos[datos.index < datos.index[0] + pd.Timedelta(days=3)]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tres_dias.index, tres_dias["y"], label="Real")
    ax.plot(tres_dias.index, tres_dias["p"], label="Predicho", linestyle="--")
    ax.legend()
    fig.autofmt_xdate()
    guardar(fig, ax, "2_serie_3_dias", "serie de 3 días", "Timestamp (UTC)", "kW")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(datos.index, datos["r"], linewidth=0.7)
    ax.axhline(0, color="black", linewidth=1)
    fig.autofmt_xdate()
    guardar(fig, ax, "3_residuos_tiempo", "residuos en el tiempo", "Timestamp (UTC)", "Predicho - real (kW)")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(datos["r"], bins=50)
    ax.axvline(0, color="black", linewidth=1)
    guardar(fig, ax, "4_histograma_residuos", "histograma de residuos", "Predicho - real (kW)", "Instantes")

    mae_hora = datos["r"].abs().groupby(datos.index.tz_convert(TZ_LOCAL).hour).mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(mae_hora.index, mae_hora.to_numpy())
    guardar(fig, ax, "5_mae_por_hora", "MAE por hora local", "Hora (Aruba)", "MAE (kW)")

    if ws100 is None:
        log.warning("Sin ws100: no se genera el gráfico de residuos frente al viento.")
        return rutas
    tramos = pd.cut(datos["ws100"], bins=6)
    grupos = [(i, g["r"].to_numpy()) for i, g in datos.groupby(tramos, observed=True)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([g for _, g in grupos])
    ax.set_xticks(range(1, len(grupos) + 1), [f"{i.left:.1f} a {i.right:.1f}" for i, _ in grupos])
    ax.axhline(0, color="black", linewidth=1)
    guardar(fig, ax, "6_residuos_vs_viento", "residuos según el viento", "ws100 (m/s)", "Predicho - real (kW)")
    return rutas


def top_errores(df, y_true, y_pred, n=20):
    """Las `n` filas de `df` con mayor error absoluto, con y_true, y_pred y error."""
    y, p = _vectores(y_true, y_pred)
    if len(df) != len(y):
        raise ValueError("df debe tener las mismas filas que y_true.")
    tabla = df.copy()
    tabla["y_true"], tabla["y_pred"], tabla["error"] = y, p, p - y
    orden = np.argsort(-np.abs(p - y), kind="stable")[:n]
    return tabla.iloc[orden]


def guardar_metricas(datos, ruta):
    """Valida el contrato 3 de EP-07 y guarda el JSON (reports/metrics/<modelo>.json)."""
    faltan = [c for c in CLAVES_JSON if c not in datos]
    for split in ("train", "test"):
        faltan += [f"{split}.{c}" for c in CLAVES_SPLIT if c not in datos.get(split, {})]
    faltan += [f"cv.{c}" for c in ("rmse_media", "rmse_std") if c not in datos.get("cv", {})]
    if faltan:
        raise ValueError(f"Faltan claves del contrato EP-07: {', '.join(faltan)}")
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return ruta


def cargar_metricas(carpeta="reports/metrics"):
    """DataFrame con una fila por modelo (columnas train.rmse, test.rmse, ...).

    Ignora los JSON que no son de modelo (split.json, cv_folds.json).
    """
    filas = []
    for ruta in sorted(Path(carpeta).glob("*.json")):
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        if isinstance(datos, dict) and "modelo" in datos and "test" in datos:
            filas.append(datos)
    return pd.json_normalize(filas, max_level=1)


def guardar_predicciones(timestamps, y_true, y_pred, split, ruta):
    """Parquet con timestamp, y_true, y_pred y split (contrato 4 de EP-07).

    `split` puede ser un texto ("test") o una secuencia, una etiqueta por fila.
    """
    y, p = _vectores(y_true, y_pred)
    tabla = pd.DataFrame({"timestamp": pd.to_datetime(np.asarray(timestamps), utc=True),
                          "y_true": y, "y_pred": p})
    tabla["split"] = split if isinstance(split, str) else np.asarray(split)
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(ruta, index=False)
    return ruta
