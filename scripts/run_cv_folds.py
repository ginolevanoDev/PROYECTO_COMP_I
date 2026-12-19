"""HU-34: folds de la validación cruzada temporal -> reports/metrics/cv_folds.json.

Guarda el rango de fechas y el tamaño de cada uno de los 5 folds de cv_temporal() sobre el train
del dataset de modelado, para el informe.

Necesita data/processed/dataset_modelado.parquet (python scripts/run_pipeline.py).
Uso: python scripts/run_cv_folds.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.models.split import datos_train, describir_folds
from src.utils.config_loader import ROOT, load_config
from src.utils.logger import get_logger

log = get_logger("run_cv_folds")


def main():
    p = load_config()["paths"]
    train = datos_train(pd.read_parquet(p["modeling"]))
    ruta = ROOT / "reports" / "metrics" / "cv_folds.json"
    folds = describir_folds(train, ruta=ruta)
    for f in folds:
        log.info("Fold %d: ajuste %d filas hasta %s | validación %d filas, %s a %s (hueco %.0f min)",
                 f["fold"], f["filas_ajuste"], f["ajuste_fin"][:16], f["filas_validacion"],
                 f["validacion_inicio"][:16], f["validacion_fin"][:16], f["hueco_min"])
    log.info("Guardado %s", ruta.relative_to(ROOT))


if __name__ == "__main__":
    main()
