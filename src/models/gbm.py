"""HU-33 (RF-10, RF-11) y HU-35 (RF-06): Modelo 2, Gradient Boosting, e importancia de variables.

Modelo: HistGradientBoostingRegressor de scikit-learn (árboles de decisión pequeños entrenados en
serie, cada uno sobre el error que dejan los anteriores), envuelto en GradientBoostingIncremental:
los árboles aprenden el cambio de potencia en 15 minutos y la predicción es potencia(t) + cambio.
El notebook notebooks/modelo_2_gbm.ipynb llama a estas funciones y dibuja.

Reglas del protocolo común (docs/design/protocolo_ajuste.md):
- Todo el ajuste se hace solo con train y la validación cruzada temporal de HU-34.
- La parada temprana interna está desactivada (separa su validación al azar); el número de
  árboles (`max_iter`) se busca como un hiperparámetro más.
- Métrica de selección: RMSE (`neg_root_mean_squared_error`). Semilla 42.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, validation_curve

SEMILLA = 42
METRICA = "neg_root_mean_squared_error"
N_ITER = 40
# Espacio de búsqueda de la tarjeta HU-33.
ESPACIO = {
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "max_iter": [200, 500, 1000],
    "max_leaf_nodes": [15, 31, 63, 127],
    "max_depth": [None, 4, 6, 8],
    "min_samples_leaf": [20, 50, 100, 200],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
}


def crear_modelo_nivel(**params):
    """HistGradientBoostingRegressor que predice directamente la potencia (primera versión, sin usar).

    Pérdida cuadrática, semilla fija y sin parada temprana. Se conserva para documentar el experimento:
    los árboles no predicen fuera del rango de potencias visto al entrenar y fallan en los folds iniciales.
    """
    return HistGradientBoostingRegressor(loss="squared_error", early_stopping=False,
                                         random_state=SEMILLA, **params)


class GradientBoostingIncremental(RegressorMixin, BaseEstimator):
    """Gradient Boosting que predice el cambio de potencia en 15 minutos.

    Entrena los árboles con y - potencia(t) y predice potencia(t) + cambio, donde potencia(t) es la
    columna `columna_base` (f_park_kw_lag0, la predicción de la persistencia). Así el nivel de potencia
    lo da el dato actual y los árboles solo tienen que aprender cuánto va a subir o bajar, un rango
    acotado que sí ven al entrenar. Los hiperparámetros son los de HistGradientBoostingRegressor.
    """

    def __init__(self, learning_rate=0.1, max_iter=100, max_leaf_nodes=31, max_depth=None,
                 min_samples_leaf=20, l2_regularization=0.0, columna_base="f_park_kw_lag0"):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.columna_base = columna_base

    def _base(self, X):
        if not isinstance(X, pd.DataFrame) or self.columna_base not in X.columns:
            raise ValueError(f"X debe ser un DataFrame con la columna '{self.columna_base}'.")
        return X[self.columna_base].to_numpy(dtype=float)

    def fit(self, X, y):
        self.arboles_ = crear_modelo_nivel(
            learning_rate=self.learning_rate, max_iter=self.max_iter, max_leaf_nodes=self.max_leaf_nodes,
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
        ).fit(X, np.asarray(y, dtype=float) - self._base(X))
        self.n_iter_ = self.arboles_.n_iter_
        self.feature_names_in_ = self.arboles_.feature_names_in_
        self.n_features_in_ = self.arboles_.n_features_in_
        return self

    def predict(self, X):
        return self._base(X) + self.arboles_.predict(X)

    def staged_predict(self, X):
        base = self._base(X)
        for cambio in self.arboles_.staged_predict(X):
            yield base + cambio


def crear_modelo(**params):
    """Modelo 2 definitivo: GradientBoostingIncremental (semilla 42, sin parada temprana)."""
    return GradientBoostingIncremental(**params)


def buscar_hiperparametros(X, y, cv, n_iter=N_ITER, n_jobs=1):
    """RandomizedSearchCV sobre ESPACIO con la validación temporal `cv`. No reentrena (refit=False).

    n_jobs=1: el modelo ya usa todos los núcleos por dentro (protocolo, apartado 5).
    """
    busqueda = RandomizedSearchCV(crear_modelo(), ESPACIO, n_iter=n_iter, scoring=METRICA, cv=cv,
                                  random_state=SEMILLA, n_jobs=n_jobs, refit=False,
                                  return_train_score=True)
    return busqueda.fit(X, y)


def tabla_busqueda(busqueda):
    """Todas las combinaciones probadas, de mejor a peor, con el RMSE medio en CV (kW)."""
    res = busqueda.cv_results_
    tabla = pd.DataFrame(res["params"])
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


def curva_iteraciones(params, X_ajuste, y_ajuste, X_val, y_val):
    """RMSE de ajuste y de validación después de cada árbol (staged_predict)."""
    modelo = crear_modelo(**params).fit(X_ajuste, y_ajuste)

    def rmse_por_etapa(X, y):
        y = np.asarray(y, dtype=float)
        return [float(np.sqrt(np.mean((p - y) ** 2))) for p in modelo.staged_predict(X)]

    ajuste, validacion = rmse_por_etapa(X_ajuste, y_ajuste), rmse_por_etapa(X_val, y_val)
    return pd.DataFrame({"arbol": np.arange(1, len(ajuste) + 1), "rmse_ajuste": ajuste,
                         "rmse_validacion": validacion})


def curva_parametro(params, nombre, valores, X, y, cv):
    """Curva de validación: RMSE medio de ajuste y de validación (CV) para cada valor de `nombre`."""
    base = {k: v for k, v in params.items() if k != nombre}
    ajuste, val = validation_curve(crear_modelo(**base), X, y, param_name=nombre, param_range=valores,
                                   cv=cv, scoring=METRICA, n_jobs=1)
    return pd.DataFrame({nombre: [str(v) for v in valores],
                         "rmse_ajuste": -ajuste.mean(axis=1), "rmse_validacion": -val.mean(axis=1),
                         "rmse_validacion_std": val.std(axis=1)})


def importancia_permutacion(modelo, X_val, y_val, n_repeats=10):
    """HU-35: cuánto empeora el RMSE (kW) al barajar cada variable en un tramo de validación.

    Se calcula sobre validación (nunca sobre test). Un valor cercano a 0 o negativo indica que el
    modelo no usa esa variable.
    """
    r = permutation_importance(modelo, X_val, y_val, scoring=METRICA, n_repeats=n_repeats,
                               random_state=SEMILLA, n_jobs=1)
    return (pd.DataFrame({"variable": list(X_val.columns), "aumento_rmse_kw": r.importances_mean,
                          "desviacion_kw": r.importances_std})
            .sort_values("aumento_rmse_kw", ascending=False).reset_index(drop=True))


def seleccion_por_k(params, ranking, X, y, cv, ks=(5, 10, None)):
    """HU-35: RMSE en CV usando solo las k variables más importantes (None = todas).

    La potencia actual (f_park_kw_lag0) se mantiene siempre, porque el modelo la usa como base.
    """
    filas = []
    for k in ks:
        columnas = list(ranking["variable"]) if k is None else list(ranking["variable"][:k])
        if "f_park_kw_lag0" in X.columns and "f_park_kw_lag0" not in columnas:
            columnas = ["f_park_kw_lag0", *columnas[:-1]]
        puntos = cross_val_score(crear_modelo(**params), X[columnas], y, cv=cv, scoring=METRICA, n_jobs=1)
        filas.append({"variables": "todas" if k is None else k, "n_variables": len(columnas),
                      "rmse_cv_media": float(-puntos.mean()), "rmse_cv_std": float(puntos.std())})
    return pd.DataFrame(filas)


def error_por_minuto(timestamps, y_true, y_pred):
    """MAE (kW) según el minuto de la hora del instante de predicción.

    park_kw sale de ERA5 horario interpolado a 5 min: dentro de cada hora la serie es casi una
    recta, y predecir t+15 es fácil cuando t y t+15 caen en el mismo tramo entre dos horas en punto.
    Esta tabla lo muestra (limitación que recoge docs/design/features.md).
    """
    minuto = pd.DatetimeIndex(pd.to_datetime(np.asarray(timestamps), utc=True)).minute
    error = np.abs(np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float))
    tabla = pd.DataFrame({"minuto": minuto, "error": error})
    return tabla.groupby("minuto")["error"].agg(mae_kw="mean", instantes="size").reset_index()
