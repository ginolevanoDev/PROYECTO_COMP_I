"""Comparativa de modelos (HU-36, RF-11).

Lee los contratos de EP-07 (reports/metrics/<modelo>.json y reports/predictions/<modelo>.parquet),
arma la tabla comparativa y propone el mejor modelo. El notebook `comparativa_modelos.ipynb` solo
llama a estas funciones y dibuja.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import evaluate as ev

COLUMNAS_TABLA = [
    "modelo", "tipo", "configuracion",
    "rmse_train", "mae_train", "r2_train",
    "rmse_test", "mae_test", "r2_test",
    "gap_rmse", "gap_pct", "cv_rmse_media", "cv_rmse_std",
    "skill", "mae_rampas_test",
    "t_entrenamiento_s", "t_prediccion_ms", "pkl_mb", "n_features", "observaciones",
]


def _configuracion(fila, max_len=90):
    """Hiperparámetros principales como texto corto: 'k=v, k=v'."""
    partes = []
    for col, valor in fila.items():
        if col.startswith("hiperparametros.") and not (isinstance(valor, float) and np.isnan(valor)):
            partes.append(f"{col.split('.', 1)[1]}={valor}")
    texto = ", ".join(partes)
    return texto if len(texto) <= max_len else texto[: max_len - 1] + "…"


def _tamano_pkl_mb(modelo, carpeta_modelos, archivo=None):
    """Tamaño en MB de `<carpeta_modelos>/<archivo>` (por defecto `<modelo>.pkl`); NaN si no existe."""
    nombre = archivo if isinstance(archivo, str) and archivo else f"{modelo}.pkl"
    ruta = Path(carpeta_modelos) / nombre
    return round(ruta.stat().st_size / 1e6, 3) if ruta.is_file() else np.nan


def tabla_comparativa(carpeta_metricas="reports/metrics", carpeta_modelos="models"):
    """Una fila por modelo con las columnas de `COLUMNAS_TABLA`.

    - `gap_rmse` = RMSE test − RMSE train (kW); `gap_pct` = ese gap sobre el RMSE de train.
    - `skill` = 1 − RMSE test / RMSE test de la persistencia (viene del JSON del modelo).
    - `pkl_mb`: tamaño de `<carpeta_modelos>/<modelo>.pkl`; NaN si el fichero no existe.
    Lanza ValueError si no hay ningún JSON de modelo en `carpeta_metricas`.
    """
    m = ev.cargar_metricas(carpeta_metricas)
    if m.empty:
        raise ValueError(f"No hay JSON de modelos en {carpeta_metricas}")
    t = pd.DataFrame({
        "modelo": m["modelo"],
        "tipo": m["tipo"],
        "configuracion": [_configuracion(f) for _, f in m.iterrows()],
        "rmse_train": m["train.rmse"], "mae_train": m["train.mae"], "r2_train": m["train.r2"],
        "rmse_test": m["test.rmse"], "mae_test": m["test.mae"], "r2_test": m["test.r2"],
        "cv_rmse_media": m["cv.rmse_media"], "cv_rmse_std": m["cv.rmse_std"],
        "skill": m["skill_vs_persistencia"],
        "mae_rampas_test": m["test.mae_rampas"],
        "t_entrenamiento_s": m["tiempo_entrenamiento_s"],
        "t_prediccion_ms": m["tiempo_prediccion_ms"],
        "n_features": m.get("n_features", np.nan),
        "observaciones": m.get("observaciones", ""),
    })
    t["gap_rmse"] = t["rmse_test"] - t["rmse_train"]
    t["gap_pct"] = 100 * t["gap_rmse"] / t["rmse_train"].replace(0, np.nan)
    archivos = m["archivo_modelo"] if "archivo_modelo" in m.columns else [None] * len(m)
    t["pkl_mb"] = [_tamano_pkl_mb(x, carpeta_modelos, a) for x, a in zip(t["modelo"], archivos)]
    return t[COLUMNAS_TABLA].sort_values("rmse_test").reset_index(drop=True)


def a_markdown(tabla, decimales=2):
    """Tabla en Markdown, sin depender de `tabulate`. Los NaN salen como '–'."""
    def celda(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.{decimales}f}"
        return str(v).replace("|", "/").replace("\n", " ")
    cab = "| " + " | ".join(tabla.columns) + " |"
    sep = "|" + "|".join("---" for _ in tabla.columns) + "|"
    filas = ["| " + " | ".join(celda(v) for v in fila) + " |" for fila in tabla.itertuples(index=False)]
    return "\n".join([cab, sep, *filas])


def _es_persistencia(fila):
    return "persist" in str(fila["modelo"]).lower() or "persist" in str(fila["tipo"]).lower()


def ranking(tabla):
    """Posición de cada modelo (1 = mejor) en los criterios numéricos de la selección.

    - generalización: menor `gap_rmse` absoluto y menor `cv_rmse_std`;
    - test: menor `rmse_test`;
    - coste: menor tiempo de entrenamiento + predicción.
    Solo entran los modelos que superan a la persistencia (`skill` > 0) y no son la propia
    persistencia. La facilidad de uso y las dependencias (4.º criterio) son cualitativas: se
    argumentan a mano en el notebook.
    """
    cand = tabla[(tabla["skill"] > 0) & ~tabla.apply(_es_persistencia, axis=1)].copy()
    if cand.empty:
        return cand
    # Si un modelo no midió el tiempo de predicción cuenta solo el de entrenamiento.
    cand["coste_s"] = cand["t_entrenamiento_s"] + cand["t_prediccion_ms"].fillna(0) / 1000
    r = pd.DataFrame({"modelo": cand["modelo"]})
    r["pos_gap"] = cand["gap_rmse"].abs().rank(method="min")
    r["pos_cv_std"] = cand["cv_rmse_std"].rank(method="min")
    r["pos_test"] = cand["rmse_test"].rank(method="min")
    r["pos_coste"] = cand["coste_s"].rank(method="min")
    r["media_posiciones"] = r[["pos_gap", "pos_cv_std", "pos_test", "pos_coste"]].mean(axis=1)
    return r.sort_values(["media_posiciones", "pos_test"]).reset_index(drop=True)


def sugerir_ganador(tabla):
    """Nombre del modelo que mejor sale en `ranking` (mejor media de posiciones; empate: mejor test).

    Es una sugerencia numérica, no la decisión: el equipo la confirma en el notebook con los
    criterios cualitativos. Devuelve None si ningún modelo supera a la persistencia.
    """
    r = ranking(tabla)
    return None if r.empty else str(r.iloc[0]["modelo"])

def cargar_predicciones(carpeta="reports/predictions", split="test"):
    """Carga las predicciones y excluye los archivos auxiliares de HU-37."""
    salida = {}
    requeridas = {"timestamp", "y_true", "y_pred", "split"}

    for ruta in sorted(Path(carpeta).glob("*.parquet")):
        # El contexto y la copia de LSTM de HU-37 son auxiliares.
        if ruta.stem.startswith("hu37_"):
            continue

        df = pd.read_parquet(ruta)

        faltan = requeridas - set(df.columns)
        if faltan:
            raise ValueError(
                f"{ruta.name}: faltan columnas {sorted(faltan)}"
            )

        df = df.loc[
            df["split"] == split,
            ["timestamp", "y_true", "y_pred"],
        ].copy()

        if df.empty:
            raise ValueError(
                f"{ruta.name}: no contiene predicciones de {split}."
            )

        salida[ruta.stem] = df.reset_index(drop=True)

    if not salida:
        raise ValueError(f"No hay predicciones en {carpeta}")

    return salida


def alinear_predicciones(preds, tolerancia=1e-6):
    """Une las predicciones de todos los modelos por `timestamp`.

    Devuelve un DataFrame indexado por timestamp con `y_true` y una columna por modelo.
    Solo quedan los instantes que tienen todos los modelos. Lanza ValueError si el `y_true` de
    algún modelo no coincide con el de los demás (no estarían evaluados sobre lo mismo).
    """
    if not preds:
        raise ValueError("No hay predicciones que alinear")
    base = None
    for nombre, df in preds.items():
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.drop_duplicates("timestamp").set_index("timestamp").sort_index()
        d = d.rename(columns={"y_pred": nombre, "y_true": f"y_true__{nombre}"})
        base = d if base is None else base.join(d, how="inner")
    cols_true = [c for c in base.columns if c.startswith("y_true__")]
    ref = base[cols_true[0]]
    for c in cols_true[1:]:
        if not np.allclose(ref, base[c], atol=tolerancia, equal_nan=True):
            raise ValueError(f"y_true distinto entre modelos ({cols_true[0]} y {c}): "
                             "no están evaluados sobre el mismo test")
    base = base.drop(columns=cols_true)
    base.insert(0, "y_true", ref)
    return base


def dias_representativos(alineado, ventana_min=15):
    """Tres días del test para dibujar: el de mayor rampa, uno típico y el más tranquilo.

    La rampa de un día es el mayor cambio de `y_true` en `ventana_min` minutos. Devuelve un
    diccionario {'rampa': fecha, 'tipico': fecha, 'tranquilo': fecha} (fechas UTC).
    """
    paso = max(int(ventana_min // 5), 1)
    y = alineado["y_true"]
    dia = y.index.floor("D")
    rampa = y.diff(paso).abs().groupby(dia).max().dropna()
    actividad = y.groupby(dia).std().dropna()
    completos = y.groupby(dia).size()
    completos = completos[completos >= 0.9 * completos.max()].index
    rampa, actividad = rampa.loc[rampa.index.isin(completos)], actividad.loc[actividad.index.isin(completos)]
    if rampa.empty:
        raise ValueError("Ningún día completo en el test para dibujar")
    mediana = actividad.median()
    return {
        "rampa": rampa.idxmax(),
        "tipico": (actividad - mediana).abs().idxmin(),
        "tranquilo": actividad.idxmin(),
    }
