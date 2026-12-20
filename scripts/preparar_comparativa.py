"""Deja en el formato de EP-07 los resultados que faltan para la comparativa (HU-36).

Uso desde la raíz del repositorio (necesita data/processed/dataset_modelado.parquet:
`python scripts/run_pipeline.py` si no existe):
    python scripts/preparar_comparativa.py

Escribe:
- reports/metrics/persistencia.json y reports/predictions/persistencia.parquet (regenerados);
- reports/metrics/modelo_3_lstm.json y reports/predictions/modelo_3_lstm.parquet, a partir de
  lstm_final.json y lstm_test_predictions.csv de la HU-70.
No toca ni los ficheros de la LSTM originales ni los del MLP y el Gradient Boosting.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import evaluate as ev  # noqa: E402
from src.models.adaptar_resultados import lstm_a_contrato, persistencia_contrato  # noqa: E402

METRICAS, PREDICCIONES = ROOT / "reports" / "metrics", ROOT / "reports" / "predictions"


def _guardar(nombre, datos, predicciones):
    ev.guardar_metricas(datos, METRICAS / f"{nombre}.json")
    ev.guardar_predicciones(predicciones["timestamp"], predicciones["y_true"], predicciones["y_pred"],
                            predicciones["split"], PREDICCIONES / f"{nombre}.parquet")


def main():
    ruta_dataset = ROOT / "data" / "processed" / "dataset_modelado.parquet"
    if not ruta_dataset.is_file():
        sys.exit(f"Falta {ruta_dataset.relative_to(ROOT)}: ejecuta antes `python scripts/run_pipeline.py`.")
    p = pd.read_parquet(ruta_dataset)
    if "timestamp" not in p.columns:
        p = p.reset_index().rename(columns={p.index.name or "index": "timestamp"})

    datos, preds = persistencia_contrato(p)
    _guardar("persistencia", datos, preds)
    rmse_pers = datos["test"]["rmse"]
    print(f"persistencia: RMSE test {rmse_pers:.2f} kW (la HU-31 daba 275,04)")

    ruta_json, ruta_csv = METRICAS / "lstm_final.json", PREDICCIONES / "lstm_test_predictions.csv"
    if not (ruta_json.is_file() and ruta_csv.is_file()):
        print("LSTM: no están lstm_final.json y lstm_test_predictions.csv; se omite.")
        return
    if ruta_csv.read_text(encoding="utf-8", errors="replace").startswith("version https://git-lfs"):
        sys.exit("lstm_test_predictions.csv es un puntero de Git LFS: ejecuta `git lfs pull` y vuelve a probar.")
    datos, preds = lstm_a_contrato(json.loads(ruta_json.read_text(encoding="utf-8")), pd.read_csv(ruta_csv),
                                   p, rmse_pers)
    _guardar("modelo_3_lstm", datos, preds)
    print(f"modelo_3_lstm: RMSE test {datos['test']['rmse']:.2f} kW, skill {datos['skill_vs_persistencia']:.3f} "
          f"({len(preds)} instantes, todos coinciden con dataset_modelado)")


if __name__ == "__main__":
    main()
