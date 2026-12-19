"""Adapta a los contratos de EP-07 los resultados que no llegaron en ese formato (HU-36).

- La persistencia (HU-31) está en `reports/persistencia_hu31.json`, con otro formato y sin predicciones.
- La LSTM (HU-70) guarda `lstm_final.json` y `lstm_test_predictions.csv` con sus propias claves, y el
  instante de cada fila es el del objetivo (t + 15 min), no el de la predicción (t).

Las dos funciones devuelven `(datos_json, predicciones)` listos para `evaluate.guardar_metricas` y
`evaluate.guardar_predicciones`. No leen ni escriben ficheros: lo hace `scripts/preparar_comparativa.py`.
"""
import numpy as np
import pandas as pd

from src.models import evaluate as ev

HORIZONTE_MIN = 15
TOLERANCIA_KW = 0.05  # el CSV de la LSTM viene de float32


def _dataset(p):
    """Copia ordenada de dataset_modelado con `timestamp` en UTC."""
    faltan = [c for c in ("timestamp", "split", "y_t15", "f_park_kw_lag0") if c not in p.columns]
    if faltan:
        raise ValueError(f"Al dataset de modelado le faltan columnas: {', '.join(faltan)}")
    p = p.copy()
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True)
    return p.sort_values("timestamp").reset_index(drop=True)


def persistencia_contrato(p):
    """Persistencia (predice la potencia actual) con las mismas métricas que el resto de modelos.

    `p` es dataset_modelado con `timestamp`, `split`, `y_t15` y `f_park_kw_lag0`.
    """
    p = _dataset(p)
    y = p["y_t15"].to_numpy(float)
    actual = p["f_park_kw_lag0"].to_numpy(float)
    train, test = (p["split"] == "train").to_numpy(), (p["split"] == "test").to_numpy()
    m_train = ev.metricas(y[train], actual[train], y_actual=actual[train])
    m_test = ev.metricas(y[test], actual[test], y_actual=actual[test])
    datos = {
        "modelo": "persistencia", "tipo": "referencia", "hiperparametros": {},
        "train": {k: m_train[k] for k in ev.CLAVES_SPLIT},
        "test": {k: m_test[k] for k in ev.CLAVES_SPLIT},
        "cv": {"rmse_media": None, "rmse_std": None},
        "skill_vs_persistencia": 0.0,
        "tiempo_entrenamiento_s": 0.0, "tiempo_prediccion_ms": 0.0, "n_features": 1,
        "observaciones": "Línea base: predice y(t+15) = potencia actual (f_park_kw_lag0). Sin parámetros, "
                         "así que no tiene validación cruzada. Regenerada desde dataset_modelado con el mismo "
                         "corte que la HU-31.",
    }
    predicciones = pd.DataFrame({"timestamp": p["timestamp"], "y_true": y, "y_pred": actual,
                                 "split": p["split"]})
    return datos, predicciones


def lstm_a_contrato(resultado, tabla, p, rmse_persistencia, nombre="modelo_3_lstm",
                    archivo_modelo="lstm_final.pkl"):
    """Convierte `lstm_final.json` + `lstm_test_predictions.csv` al contrato.

    - `resultado`: dict de `lstm_final.json`; `tabla`: DataFrame de `lstm_test_predictions.csv`
      (timestamp_objetivo, real_kw, lstm_kw, ...); `p`: dataset_modelado.
    - El instante del contrato es `timestamp_objetivo` − 15 min. Se comprueba contra dataset_modelado
      que cada fila cae en un instante que existe y que `real_kw` coincide con `y_t15`; si no, ValueError.
    - `train` sale de `metricas_ajuste` (el conjunto de ajuste de la LSTM; no tiene MAE en rampas).
    - No tiene validación cruzada, ni tiempo de predicción, ni nº de variables: quedan a None.
    """
    p = _dataset(p)
    for col in ("timestamp_objetivo", "real_kw", "lstm_kw"):
        if col not in tabla.columns:
            raise ValueError(f"Al CSV de la LSTM le falta la columna {col}")
    t = pd.DataFrame({
        "timestamp": pd.to_datetime(tabla["timestamp_objetivo"], utc=True) - pd.Timedelta(minutes=HORIZONTE_MIN),
        "real_kw": tabla["real_kw"].to_numpy(float), "y_pred": tabla["lstm_kw"].to_numpy(float),
    })
    union = t.merge(p[["timestamp", "split", "y_t15", "f_park_kw_lag0"]], on="timestamp", how="left")
    if union["y_t15"].isna().any():
        raise ValueError(f"{int(union['y_t15'].isna().sum())} filas de la LSTM no están en dataset_modelado "
                         "(¿timestamp_objetivo no es t + 15 min?)")
    dif = float(np.abs(union["real_kw"] - union["y_t15"]).max())
    if dif > TOLERANCIA_KW:
        raise ValueError(f"El real_kw de la LSTM no coincide con y_t15 (diferencia máxima {dif:.3f} kW): "
                         "no está evaluada sobre lo mismo que el resto")
    if (union["split"] != "test").any():
        raise ValueError("Hay filas de la LSTM fuera del conjunto de test")

    y_true, y_pred = union["y_t15"].to_numpy(float), union["y_pred"].to_numpy(float)
    m_test = ev.metricas(y_true, y_pred, y_actual=union["f_park_kw_lag0"].to_numpy(float))
    ajuste = resultado["metricas_ajuste"]
    conf = resultado["configuracion"]
    val = resultado.get("metricas_validacion", {})
    datos = {
        "modelo": nombre, "tipo": "red recurrente (LSTM)",
        "hiperparametros": {**{k: conf[k] for k in ("ventana", "unidades", "capas", "lr", "batch_size") if k in conf},
                            "mejor_epoca": resultado.get("mejor_epoca")},
        "train": {"rmse": float(ajuste["rmse_kw"]), "mae": float(ajuste["mae_kw"]), "r2": float(ajuste["r2"]),
                  "mae_rampas": None},
        "test": {k: m_test[k] for k in ev.CLAVES_SPLIT},
        "cv": {"rmse_media": None, "rmse_std": None},
        "skill_vs_persistencia": ev.skill(m_test["rmse"], rmse_persistencia),
        "tiempo_entrenamiento_s": float(resultado["tiempo_entrenamiento_s"]),
        "tiempo_prediccion_ms": None, "n_features": None,
        "archivo_modelo": archivo_modelo,
        "observaciones": (
            f"LSTM de PyTorch (src/models/lstm.py), ventana de {conf.get('ventana')} pasos de 5 min. "
            "Adaptado de lstm_final.json y lstm_test_predictions.csv. No tiene validación cruzada temporal: "
            f"usó una validación cronológica propia (RMSE {val.get('rmse_kw', float('nan')):.1f} kW), y su "
            "'train' es el conjunto de ajuste, sin la parte de validación. El .pkl es un PredictorLSTM "
            "(no el diccionario de export.py): necesita torch y ventanas de 12 instantes, no una fila de "
            "variables."),
    }
    predicciones = pd.DataFrame({"timestamp": union["timestamp"], "y_true": y_true, "y_pred": y_pred,
                                 "split": "test"})
    return datos, predicciones
