
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Permitimos importar desde la raiz del proyecto.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.lstm import (
    preparar_serie_lstm,
    crear_secuencias_lstm,
    PredictorLSTM,
)


def main():

    # ========================================================
    # 1. CARGAR LOS DATOS
    # ========================================================

    ruta_datos = ROOT / "data" / "processed" / "dataset_5min.parquet"
    ruta_split = ROOT / "reports" / "metrics" / "split.json"

    df = pd.read_parquet(ruta_datos)
    datos = preparar_serie_lstm(df)

    with open(ruta_split, "r", encoding="utf-8") as archivo:
        limites = json.load(archivo)

    inicio_train = pd.Timestamp(limites["train_inicio"])
    fin_train = pd.Timestamp(limites["train_fin"])

    # Fijamos una unica fecha de inicio de validacion
    # para que todas las configuraciones sean comparables.
    fechas_train = pd.date_range(
        start=inicio_train,
        end=fin_train,
        freq="5min"
    )

    posicion = int(len(fechas_train) * 0.85)
    inicio_validacion = fechas_train[posicion]

    print("Inicio de validacion:", inicio_validacion)

    # ========================================================
    # 2. CONFIGURACIONES DE HIPERPARAMETROS
    # ========================================================

    configuraciones = [
        {"ventana": 6,  "unidades": 32, "capas": 1, "lr": 0.001},
        {"ventana": 6,  "unidades": 64, "capas": 2, "lr": 0.0003},
        {"ventana": 12, "unidades": 32, "capas": 1, "lr": 0.001},
        {"ventana": 12, "unidades": 32, "capas": 2, "lr": 0.0003},
        {"ventana": 12, "unidades": 64, "capas": 1, "lr": 0.0003},
        {"ventana": 12, "unidades": 64, "capas": 2, "lr": 0.001},
        {"ventana": 24, "unidades": 32, "capas": 1, "lr": 0.0003},
        {"ventana": 24, "unidades": 64, "capas": 2, "lr": 0.001},
    ]

    resultados = []

    destino = (
        ROOT / "reports" / "metrics" / "lstm_busqueda.csv"
    )
    destino.parent.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 3. BUSQUEDA DE HIPERPARAMETROS
    # ========================================================

    for numero, config in enumerate(configuraciones, start=1):

        print()
        print("=" * 60)
        print(f"EXPERIMENTO {numero}/{len(configuraciones)}")
        print("Configuracion:", config)
        print("=" * 60)

        # Creamos las secuencias para esta ventana.
        X, y, fechas = crear_secuencias_lstm(
            datos,
            ventana=config["ventana"]
        )

        fechas = pd.DatetimeIndex(fechas)

        # Ajuste: objetivos anteriores a la validacion.
        mascara_ajuste = (
            (fechas >= inicio_train) &
            (fechas + pd.Timedelta(minutes=15) < inicio_validacion)
        )

        # Validacion: periodo comun a todas las pruebas.
        mascara_validacion = (
            (fechas >= inicio_validacion) &
            (fechas <= fin_train)
        )

        X_train = X[mascara_ajuste]
        y_train = y[mascara_ajuste]

        X_val = X[mascara_validacion]
        y_val = y[mascara_validacion]

        # Creamos una red nueva para cada experimento.
        modelo = PredictorLSTM(
            ventana=config["ventana"],
            unidades=config["unidades"],
            capas=config["capas"],
            dropout=0.2,
            lr=config["lr"],
            batch_size=128,
            epocas=30,
            paciencia=10,
            weight_decay=0.00001
        )

        # Entrenamiento exclusivamente con ajuste y validacion.
        modelo.fit(X_train, y_train, X_val, y_val)

        # Predicciones en validacion.
        predicciones = modelo.predict(X_val)

        rmse_lstm = float(np.sqrt(np.mean(
            (predicciones - y_val) ** 2
        )))

        # Modelo de referencia: persistencia.
        pred_persistencia = X_val[:, -1, 0]

        rmse_persistencia = float(np.sqrt(np.mean(
            (pred_persistencia - y_val) ** 2
        )))

        skill = 1 - rmse_lstm / rmse_persistencia

        resultado = {
            "experimento": numero,
            "ventana": config["ventana"],
            "unidades": config["unidades"],
            "capas": config["capas"],
            "lr": config["lr"],
            "rmse_validacion_kw": rmse_lstm,
            "skill_validacion": skill,
            "mejor_epoca": modelo.mejor_epoca,
            "epocas_realizadas": len(modelo.historial),
            "tiempo_entrenamiento_s": modelo.tiempo_entrenamiento_s
        }

        resultados.append(resultado)

        # Guardamos cada resultado inmediatamente.
        # Asi no perdemos experimentos ya terminados.
        tabla = pd.DataFrame(resultados)
        tabla.to_csv(destino, index=False)

        print()
        print("RMSE validacion:", round(rmse_lstm, 2), "kW")
        print("Skill:", round(skill, 4))
        print("Mejor epoca:", modelo.mejor_epoca)

    # ========================================================
    # 4. SELECCION POR VALIDACION
    # ========================================================

    tabla = pd.DataFrame(resultados)
    tabla = tabla.sort_values("rmse_validacion_kw")

    print()
    print("=" * 60)
    print("CLASIFICACION FINAL")
    print("=" * 60)

    print(tabla.to_string(index=False))

    mejor = tabla.iloc[0]

    print()
    print("Mejor configuracion:")
    print(mejor.to_string())

    # En esta busqueda NO utilizamos el conjunto de test.

    print()
    print("Resultados guardados en:", destino)


if __name__ == "__main__":
    main()
