
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Permitimos importar modulos desde la raiz del proyecto.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.lstm import (
    preparar_serie_lstm,
    crear_secuencias_lstm,
    dividir_secuencias_lstm,
    PredictorLSTM,
)


def main():
    # 1. Cargamos y preparamos el dataset.
    ruta = ROOT / "data" / "processed" / "dataset_5min.parquet"
    df = pd.read_parquet(ruta)

    datos = preparar_serie_lstm(df)
    X, y, fechas = crear_secuencias_lstm(datos, ventana=12)

    # 2. Separamos ajuste, validacion y test.
    conjuntos = dividir_secuencias_lstm(
        X, y, fechas,
        ruta_split=str(ROOT / "reports" / "metrics" / "split.json")
    )

    X_train, y_train, _ = conjuntos["ajuste"]
    X_val, y_val, _ = conjuntos["validacion"]

    # El test NO se utiliza en este experimento.

    # 3. Configuracion de nuestra LSTM.
    modelo = PredictorLSTM(
        ventana=12,
        unidades=32,
        capas=1,
        dropout=0.2,
        lr=0.001,
        batch_size=128,
        epocas=20,
        paciencia=10,
        weight_decay=0.00001
    )

    # 4. Entrenamiento con validacion temporal.
    modelo.fit(X_train, y_train, X_val, y_val)

    # 5. Evaluamos en validacion.
    predicciones = modelo.predict(X_val)

    rmse_lstm = float(np.sqrt(np.mean(
        (predicciones - y_val) ** 2
    )))

    # Persistencia: potencia del ultimo instante.
    persistencia = X_val[:, -1, 0]

    rmse_persistencia = float(np.sqrt(np.mean(
        (persistencia - y_val) ** 2
    )))

    skill = 1 - rmse_lstm / rmse_persistencia

    print("\nRESULTADOS DEL EXPERIMENTO")
    print("RMSE LSTM:", round(rmse_lstm, 2), "kW")
    print("RMSE persistencia:", round(rmse_persistencia, 2), "kW")
    print("Skill:", round(skill, 4))
    print("Mejor epoca:", modelo.mejor_epoca)
    print(
        "Tiempo entrenamiento:",
        round(modelo.tiempo_entrenamiento_s, 2),
        "segundos"
    )

    # 6. Guardamos el experimento para documentarlo.
    resultado = {
        "configuracion": {
            "ventana": 12,
            "unidades": 32,
            "capas": 1,
            "lr": 0.001,
            "batch_size": 128,
            "epocas_maximas": 20,
            "paciencia": 10
        },
        "rmse_validacion_kw": rmse_lstm,
        "rmse_persistencia_validacion_kw": rmse_persistencia,
        "skill_validacion": skill,
        "mejor_epoca": modelo.mejor_epoca,
        "tiempo_entrenamiento_s": modelo.tiempo_entrenamiento_s,
        "historial": modelo.historial
    }

    destino = ROOT / "reports" / "metrics" / "lstm_experimento_inicial.json"
    destino.parent.mkdir(parents=True, exist_ok=True)

    destino.write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Resultados guardados en:", destino)


if __name__ == "__main__":
    main()
