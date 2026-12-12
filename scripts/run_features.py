"""HU-71: dataset de modelado -> data/processed/dataset_modelado.parquet y reports/metrics/split.json.

Necesita data/processed/dataset_5min.parquet (python scripts/run_pipeline.py).
Uso: python scripts/run_features.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature.build import construir_dataset_modelado
from src.models.split import guardar_split
from src.utils.config_loader import ROOT, load_config
from src.utils.logger import get_logger

log = get_logger("run_features")


def main():
    cfg = load_config()
    p = cfg["paths"]
    datos, resumen = construir_dataset_modelado(cfg)
    p["modeling"].parent.mkdir(parents=True, exist_ok=True)
    datos.to_parquet(p["modeling"], index=False)
    guardar_split(resumen, p["split"])

    features = [c for c in datos.columns if c.startswith("f_")]
    log.info("Guardado %s: %d filas x %d features", p["modeling"].relative_to(ROOT), len(datos), len(features))
    log.info("Corte train/test: %s (train %d, test %d) -> %s", resumen["fecha_corte"],
             resumen["filas_train"], resumen["filas_test"], p["split"].relative_to(ROOT))


if __name__ == "__main__":
    main()
