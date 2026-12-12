
import sys
import json
from pathlib import Path

import pandas as pd

# Permitimos importar módulos desde la raíz del proyecto.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.persistence import evaluar_persistencia


def main():
    # Cargamos el dataset energético.
    ruta_datos = ROOT / "data" / "processed" / "dataset_5min.parquet"
    datos = pd.read_parquet(ruta_datos)

    # Evaluamos el modelo de persistencia.
    resultados = evaluar_persistencia(datos)

    # Guardamos las métricas como referencia.
    ruta_resultados = ROOT / "reports" / "persistencia_hu31.json"
    ruta_resultados.parent.mkdir(parents=True, exist_ok=True)

    with open(ruta_resultados, "w", encoding="utf-8") as archivo:
        json.dump(resultados, archivo, indent=4)

    print("Resultados del modelo de persistencia:")
    print(resultados)
    print("Guardados en:", ruta_resultados)


if __name__ == "__main__":
    main()
