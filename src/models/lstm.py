
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. ARQUITECTURA DE LA RED NEURONAL LSTM
# ============================================================

class RedLSTM(nn.Module):
    """
    Red neuronal LSTM para predecir la potencia
    del parque eolico 15 minutos despues.
    """

    def __init__(self, n_variables, unidades=64, capas=2, dropout=0.2):
        super().__init__()

        # Red recurrente LSTM.
        self.lstm = nn.LSTM(
            input_size=n_variables,
            hidden_size=unidades,
            num_layers=capas,
            batch_first=True,
            dropout=dropout if capas > 1 else 0.0
        )

        # Capa final para obtener una unica prediccion.
        self.salida = nn.Linear(unidades, 1)

    def forward(self, x):
        # Procesamos la secuencia temporal.
        secuencia, _ = self.lstm(x)

        # Utilizamos el resultado del ultimo instante.
        ultimo_instante = secuencia[:, -1, :]

        # Devolvemos la potencia predicha.
        prediccion = self.salida(ultimo_instante)

        return prediccion.squeeze(-1)


# ============================================================
# 2. PREPARACION DE LA SERIE TEMPORAL
# ============================================================

def preparar_serie_lstm(df):
    """
    Prepara una serie temporal con una fila por instante
    y las seis variables utilizadas por nuestra LSTM.
    """

    columnas = [
        "timestamp",
        "park_kw",
        "ws100_ms",
        "u100",
        "v100",
        "hora_local"
    ]

    # Seleccionamos las columnas necesarias.
    datos = df[columnas].copy()

    # Convertimos las fechas a UTC.
    datos["timestamp"] = pd.to_datetime(
        datos["timestamp"], utc=True
    )

    # Dejamos una fila por instante temporal.
    datos = datos.drop_duplicates(subset=["timestamp"])

    # Ordenamos cronologicamente.
    datos = datos.sort_values("timestamp").reset_index(drop=True)

    # Representamos la hora mediante seno y coseno.
    datos["hora_sin"] = np.sin(
        2 * np.pi * datos["hora_local"] / 24
    )

    datos["hora_cos"] = np.cos(
        2 * np.pi * datos["hora_local"] / 24
    )

    return datos


# ============================================================
# 3. VARIABLES DE ENTRADA DE NUESTRA LSTM
# ============================================================

VARIABLES_LSTM = [
    "park_kw",
    "ws100_ms",
    "u100",
    "v100",
    "hora_sin",
    "hora_cos"
]


# ============================================================
# 4. CREACION DE VENTANAS TEMPORALES
# ============================================================

def crear_secuencias_lstm(datos, ventana=12, horizonte_pasos=3):
    """
    Crea secuencias temporales para entrenar la LSTM.

    ventana=12: utiliza los ultimos 12 registros.
    horizonte_pasos=3: predice 15 minutos despues.

    Devuelve:
        X: secuencias de entrada.
        y: potencia futura.
        fechas: instante final de cada ventana.
    """

    if ventana < 1 or horizonte_pasos < 1:
        raise ValueError("La ventana y el horizonte deben ser positivos.")

    # Ordenamos los datos por fecha.
    datos = datos.sort_values("timestamp").reset_index(drop=True)

    # Comprobamos la continuidad temporal.
    diferencias = pd.to_datetime(
        datos["timestamp"], utc=True
    ).diff().dropna()

    if not diferencias.eq(pd.Timedelta(minutes=5)).all():
        raise ValueError("La serie contiene saltos temporales.")

    if len(datos) < ventana + horizonte_pasos:
        raise ValueError("No hay suficientes registros.")

    # Seleccionamos las seis variables.
    variables = datos[VARIABLES_LSTM].to_numpy(dtype=np.float32)

    # Potencia real del parque.
    potencias = datos["park_kw"].to_numpy(dtype=np.float32)

    if not np.isfinite(variables).all():
        raise ValueError("Existen valores invalidos en las variables.")

    X = []
    y = []
    fechas = []

    # Construimos las ventanas temporales.
    for fin in range(ventana - 1, len(datos) - horizonte_pasos):

        inicio = fin - ventana + 1

        # Informacion conocida hasta el instante actual.
        secuencia = variables[inicio:fin + 1]

        # Potencia 15 minutos despues.
        potencia_futura = potencias[fin + horizonte_pasos]

        X.append(secuencia)
        y.append(potencia_futura)
        fechas.append(datos.loc[fin, "timestamp"])

    return (
        np.stack(X),
        np.array(y, dtype=np.float32),
        pd.to_datetime(fechas, utc=True)
    )


# ============================================================
# 5. DIVISION TEMPORAL: AJUSTE, VALIDACION Y TEST
# ============================================================

def dividir_secuencias_lstm(
    X,
    y,
    fechas,
    ruta_split="reports/metrics/split.json",
    fraccion_validacion=0.15
):
    """
    Divide las secuencias respetando el corte temporal
    comun de los modelos del proyecto Aruba.

    El ultimo 15 % del train se reserva para validacion.
    Se deja un hueco de seguridad de 15 minutos
    entre los objetivos de ajuste y la validacion.

    El test se mantiene separado y no se utiliza
    para elegir hiperparametros.
    """

    if not 0 < fraccion_validacion < 1:
        raise ValueError("La fraccion de validacion no es valida.")

    if len(X) != len(y) or len(X) != len(fechas):
        raise ValueError("X, y y fechas deben tener igual longitud.")

    # Cargamos las fechas oficiales del proyecto.
    with open(ruta_split, "r", encoding="utf-8") as archivo:
        limites = json.load(archivo)

    fechas = pd.DatetimeIndex(pd.to_datetime(fechas, utc=True))

    inicio_train = pd.Timestamp(limites["train_inicio"])
    fin_train = pd.Timestamp(limites["train_fin"])

    inicio_test = pd.Timestamp(limites["test_inicio"])
    fin_test = pd.Timestamp(limites["test_fin"])

    # Identificamos las secuencias de train y test.
    mascara_train = (
        (fechas >= inicio_train) &
        (fechas <= fin_train)
    )

    mascara_test = (
        (fechas >= inicio_test) &
        (fechas <= fin_test)
    )

    # Calculamos el inicio del ultimo 15 % de train.
    fechas_train = fechas[mascara_train]

    posicion = int(
        len(fechas_train) * (1 - fraccion_validacion)
    )

    if posicion <= 0 or posicion >= len(fechas_train):
        raise ValueError("No hay suficientes datos para validar.")

    inicio_validacion = fechas_train[posicion]

    # Excluimos las ultimas secuencias de ajuste
    # cuyos objetivos alcanzarian la validacion.
    horizonte = pd.Timedelta(minutes=15)

    mascara_ajuste = (
        mascara_train &
        (fechas + horizonte < inicio_validacion)
    )

    mascara_validacion = (
        mascara_train &
        (fechas >= inicio_validacion)
    )

    return {
        "ajuste": (
            X[mascara_ajuste],
            y[mascara_ajuste],
            fechas[mascara_ajuste]
        ),
        "validacion": (
            X[mascara_validacion],
            y[mascara_validacion],
            fechas[mascara_validacion]
        ),
        "test": (
            X[mascara_test],
            y[mascara_test],
            fechas[mascara_test]
        )
    }


# ============================================================
# 6. ESCALADO DE VARIABLES Y POTENCIA OBJETIVO
# ============================================================

def escalar_conjuntos_lstm(conjuntos):
    """
    Normaliza las variables y la potencia objetivo.

    Los escaladores se ajustan EXCLUSIVAMENTE con
    las secuencias del conjunto de ajuste.

    Los mismos escaladores se aplican posteriormente
    a validacion y test, sin volver a ajustarlos.

    Devuelve:
        conjuntos_escalados
        escalador_X
        escalador_y
    """

    # Obtenemos exclusivamente el conjunto de ajuste.
    X_ajuste, y_ajuste, _ = conjuntos["ajuste"]

    # Creamos los dos escaladores.
    escalador_X = StandardScaler()
    escalador_y = StandardScaler()

    # StandardScaler necesita una matriz de 2 dimensiones.
    # Convertimos (muestras, pasos, variables)
    # en (muestras * pasos, variables).
    n_variables = X_ajuste.shape[2]

    X_ajuste_2d = X_ajuste.reshape(-1, n_variables)

    # Ajustamos los escaladores solo con datos de ajuste.
    escalador_X.fit(X_ajuste_2d)
    escalador_y.fit(y_ajuste.reshape(-1, 1))

    conjuntos_escalados = {}

    # Aplicamos los mismos escaladores a los tres conjuntos.
    for nombre, (X, y, fechas) in conjuntos.items():

        # Escalamos las variables de entrada.
        X_2d = X.reshape(-1, n_variables)

        X_escalado = escalador_X.transform(X_2d)

        # Recuperamos la estructura 3D de las secuencias.
        X_escalado = X_escalado.reshape(X.shape)

        # Escalamos la potencia objetivo.
        y_escalado = escalador_y.transform(
            y.reshape(-1, 1)
        ).reshape(-1)

        # PyTorch trabajara con float32.
        conjuntos_escalados[nombre] = (
            X_escalado.astype(np.float32),
            y_escalado.astype(np.float32),
            fechas
        )

    return conjuntos_escalados, escalador_X, escalador_y


# ============================================================
# 7. ENTRENAMIENTO Y PREDICCION DE LA LSTM
# ============================================================

class PredictorLSTM:
    """
    Entrena una red LSTM para predecir la potencia a 15 minutos.

    Incluye:
    - Escalado de variables y objetivo.
    - Entrenamiento con Adam y MSE.
    - Validacion temporal.
    - ReduceLROnPlateau.
    - Early stopping.
    - Prediccion en kW.
    """

    def __init__(
        self,
        ventana=12,
        unidades=64,
        capas=2,
        dropout=0.2,
        lr=0.001,
        batch_size=128,
        epocas=100,
        paciencia=10,
        weight_decay=0.00001
    ):
        self.ventana = ventana
        self.unidades = unidades
        self.capas = capas
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.epocas = epocas
        self.paciencia = paciencia
        self.weight_decay = weight_decay

        self.escalador_X = None
        self.escalador_y = None
        self.red = None
        self.state_dict = None
        self.historial = []

    def fit(self, X, y, X_validacion, y_validacion):
        """
        Entrena utilizando exclusivamente ajuste y validacion.

        X e X_validacion deben contener ventanas SIN escalar.
        Los escaladores se ajustan solo con X e y.

        No recibe ni utiliza datos de test.
        """

        np.random.seed(42)
        torch.manual_seed(42)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)

        X_validacion = np.asarray(
            X_validacion, dtype=np.float32
        )
        y_validacion = np.asarray(
            y_validacion, dtype=np.float32
        ).reshape(-1)

        if X.ndim != 3 or X_validacion.ndim != 3:
            raise ValueError("Las entradas deben ser matrices 3D.")

        if X.shape[1] != self.ventana:
            raise ValueError("La longitud de ventana no coincide.")

        if X.shape[1:] != X_validacion.shape[1:]:
            raise ValueError("Las dimensiones no coinciden.")

        if len(X) != len(y) or len(X_validacion) != len(y_validacion):
            raise ValueError("X e y tienen tamanos diferentes.")

        if len(X) == 0 or len(X_validacion) == 0:
            raise ValueError("Los conjuntos no pueden estar vacios.")

        n_variables = X.shape[2]

        # Ajustamos los escaladores exclusivamente con ajuste.
        self.escalador_X = StandardScaler()
        self.escalador_y = StandardScaler()

        self.escalador_X.fit(X.reshape(-1, n_variables))
        self.escalador_y.fit(y.reshape(-1, 1))

        # Aplicamos los mismos escaladores a ambos conjuntos.
        X_train = self.escalador_X.transform(
            X.reshape(-1, n_variables)
        ).reshape(X.shape).astype(np.float32)

        y_train = self.escalador_y.transform(
            y.reshape(-1, 1)
        ).reshape(-1).astype(np.float32)

        X_val = self.escalador_X.transform(
            X_validacion.reshape(-1, n_variables)
        ).reshape(X_validacion.shape).astype(np.float32)

        y_val = self.escalador_y.transform(
            y_validacion.reshape(-1, 1)
        ).reshape(-1).astype(np.float32)

        # Preparamos los lotes para PyTorch.
        generador = torch.Generator().manual_seed(42)

        cargador_train = DataLoader(
            TensorDataset(
                torch.from_numpy(X_train),
                torch.from_numpy(y_train)
            ),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generador
        )

        cargador_val = DataLoader(
            TensorDataset(
                torch.from_numpy(X_val),
                torch.from_numpy(y_val)
            ),
            batch_size=self.batch_size,
            shuffle=False
        )

        # Creamos la red desde cero.
        self.red = RedLSTM(
            n_variables=n_variables,
            unidades=self.unidades,
            capas=self.capas,
            dropout=self.dropout
        )

        # Funcion de perdida y optimizador.
        criterio = nn.MSELoss()

        optimizador = torch.optim.Adam(
            self.red.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        planificador = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizador,
            mode="min",
            factor=0.5,
            patience=4
        )

        mejor_perdida = float("inf")
        mejor_estado = None
        sin_mejora = 0

        self.historial = []
        inicio = time.perf_counter()

        # Entrenamiento por epocas.
        for epoca in range(1, self.epocas + 1):

            self.red.train()
            suma_train = 0.0

            for xb, yb in cargador_train:
                optimizador.zero_grad()

                predicciones = self.red(xb)
                perdida = criterio(predicciones, yb)

                perdida.backward()
                optimizador.step()

                suma_train += perdida.item() * len(xb)

            mse_train = suma_train / len(X_train)

            # Evaluamos sobre validacion sin entrenar.
            self.red.eval()
            suma_val = 0.0

            with torch.no_grad():
                for xb, yb in cargador_val:
                    predicciones = self.red(xb)
                    perdida = criterio(predicciones, yb)
                    suma_val += perdida.item() * len(xb)

            mse_val = suma_val / len(X_val)

            planificador.step(mse_val)

            self.historial.append({
                "epoca": epoca,
                "mse_train": mse_train,
                "mse_validacion": mse_val
            })

            print(
                f"Epoca {epoca}/{self.epocas} | "
                f"Train: {mse_train:.6f} | "
                f"Validacion: {mse_val:.6f}"
            )

            # Guardamos los mejores pesos.
            if mse_val < mejor_perdida - 1e-6:
                mejor_perdida = mse_val
                mejor_estado = copy.deepcopy(
                    self.red.state_dict()
                )
                self.mejor_epoca = epoca
                sin_mejora = 0
            else:
                sin_mejora += 1

            # Early stopping.
            if sin_mejora >= self.paciencia:
                print("Early stopping activado.")
                break

        # Recuperamos los pesos de la mejor epoca.
        self.red.load_state_dict(mejor_estado)
        self.red.eval()

        self.state_dict = copy.deepcopy(
            self.red.state_dict()
        )

        self.tiempo_entrenamiento_s = (
            time.perf_counter() - inicio
        )

        return self

    def predict(self, X):
        """
        Genera predicciones en kW con ventanas SIN escalar.
        """

        if self.red is None:
            raise RuntimeError("El modelo todavia no esta entrenado.")

        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 3 or X.shape[1] != self.ventana:
            raise ValueError("Forma de entrada incorrecta.")

        n_variables = self.red.lstm.input_size

        if X.shape[2] != n_variables:
            raise ValueError("Numero de variables incorrecto.")

        if len(X) == 0:
            return np.array([], dtype=float)

        # Aplicamos el escalador aprendido en entrenamiento.
        X_escalado = self.escalador_X.transform(
            X.reshape(-1, n_variables)
        ).reshape(X.shape).astype(np.float32)

        self.red.eval()
        resultados = []

        with torch.no_grad():
            for inicio in range(0, len(X_escalado), self.batch_size):
                xb = torch.from_numpy(
                    X_escalado[inicio:inicio + self.batch_size]
                )
                predicciones = self.red(xb)
                resultados.append(predicciones.numpy())

        # Recuperamos las potencias en kW.
        y_escalado = np.concatenate(resultados)

        return self.escalador_y.inverse_transform(
            y_escalado.reshape(-1, 1)
        ).reshape(-1)
