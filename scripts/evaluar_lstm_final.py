
import sys
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.lstm import (
    preparar_serie_lstm,
    crear_secuencias_lstm,
    PredictorLSTM,
)


def calcular_metricas(y_real, y_predicho):
    return {
        "mae_kw": float(mean_absolute_error(y_real, y_predicho)),
        "rmse_kw": float(
            np.sqrt(np.mean((y_real - y_predicho) ** 2))
        ),
        "r2": float(r2_score(y_real, y_predicho)),
    }


def main():

    # 1. Cargar datos y division temporal oficial.

    ruta_datos = ROOT / "data" / "processed" / "dataset_5min.parquet"
    ruta_split = ROOT / "reports" / "metrics" / "split.json"

    datos = preparar_serie_lstm(pd.read_parquet(ruta_datos))

    with open(ruta_split, "r", encoding="utf-8") as archivo:
        limites = json.load(archivo)

    inicio_train = pd.Timestamp(limites["train_inicio"])
    fin_train = pd.Timestamp(limites["train_fin"])
    inicio_test = pd.Timestamp(limites["test_inicio"])
    fin_test = pd.Timestamp(limites["test_fin"])

    # 2. Arquitectura seleccionada por validacion.

    VENTANA = 12
    UNIDADES = 32
    CAPAS = 1
    LR = 0.001

    X, y, fechas = crear_secuencias_lstm(
        datos,
        ventana=VENTANA,
        horizonte_pasos=3,
    )

    fechas = pd.DatetimeIndex(fechas)

    # Reproducimos exactamente el periodo de validacion
    # utilizado en la comparacion de finalistas.

    fechas_train = pd.date_range(
        start=inicio_train,
        end=fin_train,
        freq="5min",
    )

    posicion = int(len(fechas_train) * 0.85)
    inicio_validacion = fechas_train[posicion]

    mascara_ajuste = (
        (fechas >= inicio_train)
        & (
            fechas + pd.Timedelta(minutes=15)
            < inicio_validacion
        )
    )

    mascara_validacion = (
        (fechas >= inicio_validacion)
        & (fechas <= fin_train)
    )

    mascara_test = (
        (fechas >= inicio_test)
        & (fechas <= fin_test)
    )

    X_train = X[mascara_ajuste]
    y_train = y[mascara_ajuste]

    X_val = X[mascara_validacion]
    y_val = y[mascara_validacion]

    X_test = X[mascara_test]
    y_test = y[mascara_test]
    fechas_test = fechas[mascara_test]

    print("Muestras de ajuste:", len(y_train))
    print("Muestras de validacion:", len(y_val))
    print("Muestras de test:", len(y_test))

    # 3. Entrenar el modelo definitivo.
    # No usamos test para entrenar ni seleccionar epoca.

    modelo = PredictorLSTM(
        ventana=VENTANA,
        unidades=UNIDADES,
        capas=CAPAS,
        dropout=0.2,
        lr=LR,
        batch_size=128,
        epocas=100,
        paciencia=10,
        weight_decay=0.00001,
    )

    modelo.fit(
        X_train,
        y_train,
        X_val,
        y_val,
    )

    # 4. Predicciones y metricas.

    pred_train = modelo.predict(X_train)
    pred_val = modelo.predict(X_val)

    # Evaluacion final de test con los pesos
    # seleccionados exclusivamente en validacion.
    pred_test = modelo.predict(X_test)

    metricas_train = calcular_metricas(y_train, pred_train)
    metricas_val = calcular_metricas(y_val, pred_val)
    metricas_test = calcular_metricas(y_test, pred_test)

    # Persistencia: ultima potencia conocida.
    pred_persistencia = X_test[:, -1, 0]
    metricas_persistencia = calcular_metricas(
        y_test,
        pred_persistencia,
    )

    skill_test = (
        1
        - metricas_test["rmse_kw"]
        / metricas_persistencia["rmse_kw"]
    )

    print()
    print("=" * 60)
    print("EVALUACION FINAL LSTM")
    print("=" * 60)

    print("Mejor epoca:", modelo.mejor_epoca)

    print()
    print("AJUSTE:")
    print(metricas_train)

    print()
    print("VALIDACION:")
    print(metricas_val)

    print()
    print("TEST:")
    print(metricas_test)

    print()
    print("PERSISTENCIA EN TEST:")
    print(metricas_persistencia)

    print()
    print("Skill LSTM frente a persistencia en test:",
          round(skill_test, 4))

    # 5. Guardar modelo entrenado en formato pickle.

    ruta_modelo = ROOT / "models" / "lstm_final.pkl"
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)

    with open(ruta_modelo, "wb") as archivo:
        pickle.dump(modelo, archivo)

    # Verificamos que el modelo se puede cargar
    # y sigue produciendo las mismas predicciones.

    with open(ruta_modelo, "rb") as archivo:
        modelo_cargado = pickle.load(archivo)

    pred_verificacion = modelo_cargado.predict(X_test[:10])

    if not np.allclose(
        pred_verificacion,
        pred_test[:10],
        rtol=1e-5,
        atol=1e-3,
    ):
        raise RuntimeError(
            "El modelo cargado no reproduce las predicciones."
        )

    print()
    print("Modelo pickle verificado correctamente.")
    print("Archivo:", ruta_modelo)

    # 6. Guardar predicciones para los graficos.

    ruta_predicciones = (
        ROOT / "reports" / "predictions"
        / "lstm_test_predictions.csv"
    )

    ruta_predicciones.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tabla_predicciones = pd.DataFrame({
        "timestamp_objetivo": (
            fechas_test + pd.Timedelta(minutes=15)
        ),
        "real_kw": y_test,
        "lstm_kw": pred_test,
        "persistencia_kw": pred_persistencia,
        "residuo_kw": y_test - pred_test,
    })

    tabla_predicciones.to_csv(
        ruta_predicciones,
        index=False,
    )

    # 7. Guardar metricas e historial.

    resultado = {
        "modelo": "PyTorch LSTM",
        "configuracion": {
            "ventana": VENTANA,
            "unidades": UNIDADES,
            "capas": CAPAS,
            "lr": LR,
            "batch_size": 128,
            "horizonte_min": 15,
            "epocas_maximas": 100,
            "paciencia": 10,
        },
        "inicio_validacion": str(inicio_validacion),
        "mejor_epoca": modelo.mejor_epoca,
        "tiempo_entrenamiento_s": modelo.tiempo_entrenamiento_s,
        "muestras": {
            "ajuste": len(y_train),
            "validacion": len(y_val),
            "test": len(y_test),
        },
        "metricas_ajuste": metricas_train,
        "metricas_validacion": metricas_val,
        "metricas_test": metricas_test,
        "metricas_persistencia_test": metricas_persistencia,
        "skill_test": float(skill_test),
        "historial": modelo.historial,
    }

    ruta_metricas = (
        ROOT / "reports" / "metrics" / "lstm_final.json"
    )

    ruta_metricas.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ruta_metricas.write_text(
        json.dumps(
            resultado,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("Metricas guardadas en:", ruta_metricas)
    print("Predicciones guardadas en:", ruta_predicciones)


if __name__ == "__main__":
    main()
