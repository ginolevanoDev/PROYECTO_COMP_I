"""Genera ficheros de EJEMPLO para desarrollar la comparativa (HU-36) sin esperar a los modelos.

Uso desde la raíz del repositorio:
    python scripts/generar_ejemplos_comparativa.py

Escribe en reports/ejemplos/ (no toca reports/metrics ni reports/predictions):
- persistencia: métricas REALES (predice f_park_kw_lag0) sobre dataset_modelado.parquet;
- ejemplo_mlp, ejemplo_gbm, ejemplo_lstm: predicciones INVENTADAS (valor real + ruido) para que
  el notebook tenga algo que comparar. Sus números no significan nada.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import evaluate as ev  # noqa: E402

DESTINO = ROOT / "reports" / "ejemplos"
# nombre -> (ruido en train, ruido en test, tipo, t_entrenamiento_s, t_prediccion_ms)
FALSOS = {
    "ejemplo_mlp": (80, 140, "red neuronal (ejemplo)", 95.0, 30.0),
    "ejemplo_gbm": (60, 105, "árboles (ejemplo)", 40.0, 12.0),
    "ejemplo_lstm": (70, 125, "red recurrente (ejemplo)", 320.0, 85.0),
}


def _datos():
    p = pd.read_parquet(ROOT / "data" / "processed" / "dataset_modelado.parquet")
    if "timestamp" not in p.columns:
        p = p.reset_index().rename(columns={p.index.name or "index": "timestamp"})
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True)
    return p.sort_values("timestamp").reset_index(drop=True)


def _json(nombre, tipo, hiper, m_train, m_test, rmse_pers, t_train, t_pred, n_feat, obs, cv_std):
    return {
        "modelo": nombre, "tipo": tipo, "hiperparametros": hiper,
        "train": {k: m_train[k] for k in ("rmse", "mae", "r2", "mae_rampas")},
        "test": {k: m_test[k] for k in ("rmse", "mae", "r2", "mae_rampas")},
        "cv": {"rmse_media": m_train["rmse"] * 1.05, "rmse_std": cv_std},
        "skill_vs_persistencia": ev.skill(m_test["rmse"], rmse_pers),
        "tiempo_entrenamiento_s": t_train, "tiempo_prediccion_ms": t_pred,
        "n_features": n_feat, "observaciones": obs,
    }


def main():
    p = _datos()
    feats = [c for c in p.columns if c.startswith("f_")]
    rng = np.random.default_rng(42)
    train, test = p["split"] == "train", p["split"] == "test"
    y, actual = p["y_t15"].to_numpy(), p["f_park_kw_lag0"].to_numpy()

    def met(mask, pred):
        return ev.metricas(y[mask], pred[mask], y_actual=actual[mask])

    pers = actual.copy()
    rmse_pers = met(test, pers)["rmse"]
    modelos = {"persistencia": (pers, "referencia", {}, 0.0, 0.1, 1, "Real: predice la potencia actual", 0.0)}
    for nombre, (r_tr, r_te, tipo, t_tr, t_pr) in FALSOS.items():
        ruido = np.where(train, rng.normal(0, r_tr, len(p)), rng.normal(0, r_te, len(p)))
        modelos[nombre] = (np.clip(y + ruido, 0, None), tipo, {"ejemplo": True}, t_tr, t_pr,
                           len(feats), "EJEMPLO con datos inventados: no usar", r_te * 0.1)

    for nombre, (pred, tipo, hiper, t_tr, t_pr, n_feat, obs, cv_std) in modelos.items():
        mt, ms = met(train, pred), met(test, pred)
        ev.guardar_metricas(_json(nombre, tipo, hiper, mt, ms, rmse_pers, t_tr, t_pr, n_feat, obs, cv_std),
                            DESTINO / "metrics" / f"{nombre}.json")
        ev.guardar_predicciones(p["timestamp"], y, pred, p["split"],
                                DESTINO / "predictions" / f"{nombre}.parquet")
    print(f"Ejemplos escritos en {DESTINO} ({len(modelos)} modelos). RMSE test persistencia: {rmse_pers:.1f} kW")


if __name__ == "__main__":
    main()
