"""HU-37: prepara el contexto y alinea predicciones para analizar errores.

No entrena modelos ni modifica las predicciones originales.
El notebook de análisis utiliza los archivos resultantes de reports/.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    carpeta = ROOT / "reports" / "predictions"

    # Contexto meteorológico y objetivos del dataset de modelado.
    datos = pd.read_parquet(
        ROOT / "data" / "processed" / "dataset_modelado.parquet"
    )
    columnas = ["timestamp", "ws100_ms", "park_kw", "y_t15", "split"]
    contexto = datos[columnas].copy()
    contexto["timestamp"] = pd.to_datetime(
        contexto["timestamp"], utc=True
    )

    if contexto["timestamp"].duplicated().any():
        raise ValueError("El contexto contiene fechas duplicadas.")

    # El CSV LSTM fecha el objetivo futuro: recuperamos la emisión t.
    lstm = pd.read_csv(carpeta / "lstm_test_predictions.csv")
    lstm["timestamp"] = (
        pd.to_datetime(lstm["timestamp_objetivo"], utc=True)
        - pd.Timedelta(minutes=15)
    )
    lstm = lstm.rename(
        columns={"real_kw": "y_true", "lstm_kw": "y_pred"}
    )
    lstm["split"] = "test"

    # Validamos que cada predicción corresponde al objetivo correcto.
    comprobacion = lstm.merge(
        contexto[["timestamp", "y_t15", "split"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
        suffixes=("", "_contexto"),
    )

    if comprobacion["y_t15"].isna().any():
        raise ValueError("Hay predicciones LSTM sin correspondencia.")

    if not comprobacion["split_contexto"].eq("test").all():
        raise ValueError("Hay predicciones LSTM fuera del periodo de test.")

    valores = comprobacion[
        ["y_true", "y_pred", "persistencia_kw", "y_t15"]
    ].to_numpy(dtype=float)

    if not np.isfinite(valores).all():
        raise ValueError("Las predicciones contienen nulos o infinitos.")

    diferencia = (
        comprobacion["y_true"] - comprobacion["y_t15"]
    ).abs().max()

    # Tolerancia pequeña para diferencias de precisión numérica.
    if diferencia >= 0.1:
        raise ValueError(
            f"Los objetivos no coinciden: diferencia máxima {diferencia} kW."
        )

    # Escribimos únicamente los archivos auxiliares de HU-37.
    carpeta.mkdir(parents=True, exist_ok=True)
    contexto.to_parquet(
        carpeta / "hu37_contexto.parquet", index=False
    )
    lstm[
        ["timestamp", "y_true", "y_pred", "split", "persistencia_kw"]
    ].to_parquet(
        carpeta / "hu37_lstm.parquet", index=False
    )

    print(f"Contexto guardado: {len(contexto)} filas")
    print(f"LSTM alineada: {len(lstm)} predicciones de test")
    print(f"Diferencia máxima entre objetivos: {diferencia:.8f} kW")
    print("Preparación completada. No se ha entrenado ningún modelo.")


if __name__ == "__main__":
    main()