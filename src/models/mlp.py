"""HU-32 (RF-10, RF-11): Modelo 1, red neuronal multicapa (MLP) creada desde cero.

Modelo: MLPRegressor de scikit-learn (red densa entrenada con retropropagación y Adam), envuelto en
MLPIncremental, que incluye el escalado de las variables y del objetivo y predice el cambio de
potencia en 15 minutos: predicción = potencia(t) + cambio. Así el .pkl lleva dentro todo el
preprocesamiento. El notebook notebooks/modelo_1_mlp.ipynb llama a estas funciones y dibuja.

Reglas del protocolo común (docs/design/protocolo_ajuste.md):
- Todo el ajuste se hace solo con train y la validación cruzada temporal de HU-34.
- La parada temprana con validación interna (`early_stopping`) está desactivada, porque separa su
  validación al azar. El número máximo de épocas (`max_iter`) se busca como un hiperparámetro más.
  Se mantiene el criterio de parada sobre la pérdida de entrenamiento (`tol`, `n_iter_no_change`),
  que no mira ningún dato de validación.
- Métrica de selección: RMSE (`neg_root_mean_squared_error`). Semilla 42.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RandomizedSearchCV, validation_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SEMILLA = 42
METRICA = "neg_root_mean_squared_error"
N_ITER = 30
# Espacio de búsqueda de la tarjeta HU-32 (+ max_iter, que sustituye a la parada temprana aleatoria).
ESPACIO = {
    "hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64), (128, 64, 32)],
    "alpha": loguniform(1e-6, 1e-2),
    "learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3],
    "batch_size": [64, 256, 1024],
    "max_iter": [100, 200, 400],
}


class MLPIncremental(RegressorMixin, BaseEstimator):
    """MLP con el preprocesamiento dentro, que por defecto predice el cambio de potencia en 15 min.

    Pasos de `fit`:
    1. Escala las variables con StandardScaler (media 0, desviación 1), ajustado solo con los datos de fit.
    2. Calcula el objetivo: `y - potencia(t)` si objetivo="cambio", o `y` si objetivo="nivel".
    3. Si escalar_objetivo=True, lo estandariza (la red aprende mejor salidas de orden 1 que de miles de kW).
    4. Entrena un MLPRegressor (ReLU, Adam, pérdida cuadrática, L2 = alpha) sin parada temprana aleatoria.

    `predict` deshace los pasos 3 y 2. La columna `columna_base` (f_park_kw_lag0) es la potencia actual,
    la misma que usa la persistencia.
    """

    def __init__(self, hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-4, learning_rate_init=1e-3,
                 batch_size=256, max_iter=200, objetivo="cambio", escalar_objetivo=True,
                 columna_base="f_park_kw_lag0", random_state=SEMILLA):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.objetivo = objetivo
        self.escalar_objetivo = escalar_objetivo
        self.columna_base = columna_base
        self.random_state = random_state

    # --- utilidades internas ---
    def _base(self, X):
        if not isinstance(X, pd.DataFrame) or self.columna_base not in X.columns:
            raise ValueError(f"X debe ser un DataFrame con la columna '{self.columna_base}'.")
        if self.objetivo not in ("cambio", "nivel"):
            raise ValueError("objetivo debe ser 'cambio' o 'nivel'.")
        return X[self.columna_base].to_numpy(dtype=float) if self.objetivo == "cambio" else 0.0

    def _red(self, max_iter=None):
        return MLPRegressor(hidden_layer_sizes=self.hidden_layer_sizes, activation=self.activation,
                            solver="adam", alpha=self.alpha, learning_rate_init=self.learning_rate_init,
                            batch_size=self.batch_size, max_iter=max_iter or self.max_iter,
                            early_stopping=False, shuffle=True, random_state=self.random_state)

    def _preparar(self, X, y):
        """Ajusta los escaladores y devuelve (X escalada, objetivo escalado)."""
        self.escalador_x_ = StandardScaler().fit(X)
        objetivo = np.asarray(y, dtype=float) - self._base(X)
        if self.escalar_objetivo:
            self.media_y_, self.escala_y_ = float(objetivo.mean()), float(objetivo.std()) or 1.0
        else:
            self.media_y_, self.escala_y_ = 0.0, 1.0
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self.escalador_x_.transform(X), (objetivo - self.media_y_) / self.escala_y_

    def _deshacer(self, X, salida):
        return self._base(X) + np.asarray(salida, dtype=float) * self.escala_y_ + self.media_y_

    # --- API de scikit-learn ---
    def fit(self, X, y):
        Xs, ys = self._preparar(X, y)
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always", ConvergenceWarning)
            self.red_ = self._red().fit(Xs, ys)
        # True si se agotaron las épocas antes de que la pérdida de entrenamiento se estabilizara.
        self.llego_a_max_iter_ = any(issubclass(a.category, ConvergenceWarning) for a in avisos)
        self.n_iter_ = self.red_.n_iter_
        self.loss_curve_ = list(self.red_.loss_curve_)
        return self

    def predict(self, X):
        return self._deshacer(X, self.red_.predict(self.escalador_x_.transform(X[self.feature_names_in_])))

    def entrenar_por_epocas(self, X, y, X_val, y_val, n_epocas):
        """Entrena época a época (partial_fit) y devuelve el RMSE de ajuste y de validación tras cada una (kW).

        Sirve para dibujar la curva de aprendizaje por épocas; deja el modelo entrenado.
        """
        Xs, ys = self._preparar(X, y)
        Xv = self.escalador_x_.transform(X_val)
        y, y_val = np.asarray(y, dtype=float), np.asarray(y_val, dtype=float)
        self.red_ = self._red(max_iter=1)
        filas = []
        for epoca in range(1, n_epocas + 1):
            self.red_.partial_fit(Xs, ys)
            filas.append({
                "epoca": epoca,
                "rmse_ajuste": float(np.sqrt(np.mean((self._deshacer(X, self.red_.predict(Xs)) - y) ** 2))),
                "rmse_validacion": float(np.sqrt(np.mean((self._deshacer(X_val, self.red_.predict(Xv)) - y_val) ** 2))),
            })
        self.n_iter_ = n_epocas
        self.loss_curve_ = list(self.red_.loss_curve_)
        return pd.DataFrame(filas)


def crear_modelo(**params):
    """Modelo 1 definitivo: MLPIncremental (cambio de potencia, objetivo escalado, semilla 42)."""
    return MLPIncremental(**params)


def buscar_hiperparametros(X, y, cv, n_iter=N_ITER, n_jobs=-1):
    """RandomizedSearchCV sobre ESPACIO con la validación temporal `cv`. No reentrena (refit=False).

    n_jobs=-1: el MLP usa un núcleo por entrenamiento, así que se paralelizan los folds (protocolo, apartado 5).
    """
    busqueda = RandomizedSearchCV(crear_modelo(), ESPACIO, n_iter=n_iter, scoring=METRICA, cv=cv,
                                  random_state=SEMILLA, n_jobs=n_jobs, refit=False, return_train_score=True)
    return busqueda.fit(X, y)


def tabla_busqueda(busqueda):
    """Todas las combinaciones probadas, de mejor a peor, con el RMSE medio en CV (kW)."""
    res = busqueda.cv_results_
    tabla = pd.DataFrame(res["params"])
    if "hidden_layer_sizes" in tabla:
        tabla["hidden_layer_sizes"] = tabla["hidden_layer_sizes"].astype(str)
    tabla["rmse_cv_media"] = -res["mean_test_score"]
    tabla["rmse_cv_std"] = res["std_test_score"]
    tabla["rmse_ajuste_media"] = -res["mean_train_score"]
    tabla["segundos_ajuste"] = res["mean_fit_time"]
    return tabla.sort_values("rmse_cv_media").reset_index(drop=True)


def resumen_cv(busqueda):
    """{'rmse_media', 'rmse_std'} de la mejor combinación (contrato EP-07)."""
    i = busqueda.best_index_
    return {"rmse_media": float(-busqueda.cv_results_["mean_test_score"][i]),
            "rmse_std": float(busqueda.cv_results_["std_test_score"][i])}


def hiperparametros_json(params):
    """Hiperparámetros en tipos que JSON acepta (las tuplas de capas pasan a listas)."""
    salida = {}
    for k, v in params.items():
        if isinstance(v, tuple):
            v = list(v)
        elif isinstance(v, np.generic):
            v = v.item()
        salida[k] = v
    return salida


def curva_parametro(params, nombre, valores, X, y, cv, n_jobs=-1):
    """Curva de validación: RMSE medio de ajuste y de validación (CV) para cada valor de `nombre`."""
    base = {k: v for k, v in params.items() if k != nombre}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ajuste, val = validation_curve(crear_modelo(**base), X, y, param_name=nombre, param_range=valores,
                                       cv=cv, scoring=METRICA, n_jobs=n_jobs)
    return pd.DataFrame({nombre: [str(v) for v in valores],
                         "rmse_ajuste": -ajuste.mean(axis=1), "rmse_validacion": -val.mean(axis=1),
                         "rmse_validacion_std": val.std(axis=1)})


def rmse_por_fold(modelo, X, y, cv):
    """RMSE (kW) de `modelo` en cada fold de validación, entrenando un clon en el ajuste de ese fold."""
    y = np.asarray(y, dtype=float)
    resultado = []
    for ajuste, validacion in cv.split(X):
        m = clone(modelo).fit(X.iloc[ajuste], y[ajuste])
        resultado.append(float(np.sqrt(np.mean((m.predict(X.iloc[validacion]) - y[validacion]) ** 2))))
    return np.array(resultado)
