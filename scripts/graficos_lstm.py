
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RUTA_METRICAS = (
    ROOT / "reports" / "metrics" / "lstm_final.json"
)

RUTA_PREDICCIONES = (
    ROOT / "reports" / "predictions"
    / "lstm_test_predictions.csv"
)

CARPETA_GRAFICOS = (
    ROOT / "reports" / "figures" / "lstm"
)


def guardar_grafico(figura, nombre):
    ruta = CARPETA_GRAFICOS / nombre

    figura.tight_layout()
    figura.savefig(
        ruta,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figura)

    print("Grafico guardado:", ruta)


def main():

    # ========================================================
    # 1. CARGAR RESULTADOS
    # ========================================================

    CARPETA_GRAFICOS.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        RUTA_METRICAS,
        "r",
        encoding="utf-8",
    ) as archivo:
        resultados = json.load(archivo)

    datos = pd.read_csv(
        RUTA_PREDICCIONES,
        parse_dates=["timestamp_objetivo"],
    )

    historial = pd.DataFrame(
        resultados["historial"]
    )

    historial = historial.sort_values("epoca")

    real = datos["real_kw"].to_numpy()
    pred_lstm = datos["lstm_kw"].to_numpy()
    pred_persistencia = datos[
        "persistencia_kw"
    ].to_numpy()

    residuos_lstm = real - pred_lstm
    residuos_persistencia = real - pred_persistencia

    # ========================================================
    # 2. GRAFICO 1: CURVAS DE APRENDIZAJE
    # ========================================================

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        historial["epoca"],
        historial["mse_train"],
        label="Entrenamiento",
        linewidth=2,
    )

    ax.plot(
        historial["epoca"],
        historial["mse_validacion"],
        label="Validacion",
        linewidth=2,
    )

    ax.axvline(
        resultados["mejor_epoca"],
        color="gray",
        linestyle="--",
        label="Mejor epoca",
    )

    ax.set_yscale("log")

    ax.set_title("LSTM - Curvas de aprendizaje")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("MSE normalizado")
    ax.legend()
    ax.grid(True, alpha=0.3)

    guardar_grafico(
        fig,
        "01_curvas_aprendizaje.png",
    )

    # ========================================================
    # 3. GRAFICO 2: SERIE TEMPORAL EN TEST
    # ========================================================

    # Mostramos las primeras 24 horas aproximadamente.
    muestra = datos.iloc[:288]

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        muestra["timestamp_objetivo"],
        muestra["real_kw"],
        label="Potencia real del dataset",
        linewidth=2,
    )

    ax.plot(
        muestra["timestamp_objetivo"],
        muestra["lstm_kw"],
        label="Prediccion LSTM",
        linewidth=1.5,
    )

    ax.plot(
        muestra["timestamp_objetivo"],
        muestra["persistencia_kw"],
        label="Persistencia",
        linestyle="--",
        alpha=0.7,
    )

    ax.set_title(
        "Prediccion de potencia eolica - Horizonte 15 min"
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Potencia (kW)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax.tick_params(
        axis="x",
        labelrotation=30,
    )

    guardar_grafico(
        fig,
        "02_serie_temporal_test.png",
    )

    # ========================================================
    # 4. GRAFICO 3: REAL FRENTE A PREDICHO
    # ========================================================

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        real,
        pred_lstm,
        alpha=0.25,
        s=12,
        label="Predicciones LSTM",
    )

    minimo = min(real.min(), pred_lstm.min())
    maximo = max(real.max(), pred_lstm.max())

    ax.plot(
        [minimo, maximo],
        [minimo, maximo],
        "k--",
        label="Prediccion perfecta",
    )

    ax.set_title("LSTM - Real vs predicho en test")
    ax.set_xlabel("Potencia real (kW)")
    ax.set_ylabel("Potencia predicha (kW)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    guardar_grafico(
        fig,
        "03_real_vs_predicho.png",
    )

    # ========================================================
    # 5. GRAFICO 4: RESIDUOS FRENTE A PREDICCION
    # ========================================================

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        pred_lstm,
        residuos_lstm,
        alpha=0.3,
        s=12,
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
    )

    ax.set_title("LSTM - Analisis de residuos")
    ax.set_xlabel("Potencia predicha (kW)")
    ax.set_ylabel("Error: real - predicho (kW)")
    ax.grid(True, alpha=0.3)

    guardar_grafico(
        fig,
        "04_residuos.png",
    )

    # ========================================================
    # 6. GRAFICO 5: DISTRIBUCION DE ERRORES
    # ========================================================

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        residuos_persistencia,
        bins=60,
        alpha=0.45,
        label="Persistencia",
    )

    ax.hist(
        residuos_lstm,
        bins=60,
        alpha=0.7,
        label="LSTM",
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
    )

    ax.set_title(
        "Distribucion de errores en test"
    )
    ax.set_xlabel("Error (kW)")
    ax.set_ylabel("Frecuencia")
    ax.legend()
    ax.grid(True, alpha=0.3)

    guardar_grafico(
        fig,
        "05_distribucion_errores.png",
    )

    # ========================================================
    # 7. GRAFICO 6: COMPARACION DE METRICAS
    # ========================================================

    metricas_lstm = resultados["metricas_test"]

    metricas_base = resultados[
        "metricas_persistencia_test"
    ]

    nombres = ["MAE", "RMSE"]

    valores_lstm = [
        metricas_lstm["mae_kw"],
        metricas_lstm["rmse_kw"],
    ]

    valores_base = [
        metricas_base["mae_kw"],
        metricas_base["rmse_kw"],
    ]

    posiciones = np.arange(len(nombres))
    ancho = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    barras_lstm = ax.bar(
        posiciones - ancho / 2,
        valores_lstm,
        ancho,
        label="LSTM",
    )

    barras_base = ax.bar(
        posiciones + ancho / 2,
        valores_base,
        ancho,
        label="Persistencia",
    )

    ax.bar_label(
        barras_lstm,
        fmt="%.1f",
        padding=3,
    )

    ax.bar_label(
        barras_base,
        fmt="%.1f",
        padding=3,
    )

    ax.set_xticks(posiciones)
    ax.set_xticklabels(nombres)

    ax.set_title(
        "Comparacion LSTM vs persistencia - Test"
    )
    ax.set_ylabel("Error (kW)")
    ax.legend()
    ax.grid(
        True,
        axis="y",
        alpha=0.3,
    )

    guardar_grafico(
        fig,
        "06_comparacion_metricas.png",
    )

    print()
    print("=" * 50)
    print("LOS SEIS GRAFICOS SE HAN GENERADO")
    print("=" * 50)
    print("Carpeta:", CARPETA_GRAFICOS)


if __name__ == "__main__":
    main()
