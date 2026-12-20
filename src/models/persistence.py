
import pandas as pd
from math import sqrt
from sklearn.metrics import mean_squared_error, r2_score
from src.models.split import dividir_train_test


def obtener_potencia_unica(df):
    """
    Obtiene una única potencia del parque eólico por instante.
    """

    datos = df[["timestamp", "park_kw"]].copy()

    datos["timestamp"] = pd.to_datetime(
        datos["timestamp"], utc=True
    )

    if datos.empty or datos.isna().any().any():
        raise ValueError("Hay datos vacíos o valores nulos.")

    # Comprueba que las estaciones tengan la misma potencia
    # para un mismo instante.
    if datos.groupby("timestamp")["park_kw"].nunique().gt(1).any():
        raise ValueError("Hay potencias diferentes para el mismo instante.")

    # Eliminamos los registros repetidos por instante.
    datos = datos.drop_duplicates(subset="timestamp")

    # Ordenamos los datos cronológicamente.
    datos = datos.sort_values("timestamp")

    return datos.reset_index(drop=True)



def crear_predicciones_persistencia(datos):
    """
    Predice la potencia del parque dentro de 15 minutos
    utilizando la potencia actual.
    """

    datos = datos.copy()

    # Calculamos el instante que queremos predecir.
    datos["fecha_objetivo"] = datos["timestamp"] + pd.Timedelta(minutes=15)

    # Buscamos la potencia real de ese instante futuro.
    futuras = datos[["timestamp", "park_kw"]].rename(
        columns={
            "timestamp": "fecha_objetivo",
            "park_kw": "potencia_real_15min_kw"
        }
    )

    predicciones = datos.merge(
        futuras,
        on="fecha_objetivo",
        how="left",
        validate="one_to_one"
    )

    # Modelo de persistencia: potencia futura = potencia actual.
    predicciones["potencia_predicha_15min_kw"] = predicciones["park_kw"]

    # Eliminamos los instantes sin una potencia futura disponible.
    predicciones = predicciones.dropna(
        subset=["potencia_real_15min_kw"]
    )

    return predicciones.reset_index(drop=True)



def evaluar_persistencia(df):
    """
    Evalúa el modelo de persistencia en el conjunto de test.
    """

    # Dividimos cronológicamente los datos.
    train, test = dividir_train_test(df)

    # Nos quedamos con una potencia por instante.
    datos_test = obtener_potencia_unica(test)

    # Realizamos las predicciones de persistencia.
    predicciones = crear_predicciones_persistencia(datos_test)

    if len(predicciones) < 2:
        raise ValueError("No hay suficientes datos para evaluar.")

    # Obtenemos los valores reales y predichos.
    reales = predicciones["potencia_real_15min_kw"]
    predichos = predicciones["potencia_predicha_15min_kw"]

    # Calculamos las métricas.
    rmse = sqrt(mean_squared_error(reales, predichos))
    r2 = r2_score(reales, predichos)

    return {
        "RMSE_kw": rmse,
        "R2": r2,
        "predicciones_evaluadas": len(predicciones)
    }
