import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.export import cargar_modelo, guardar_modelo, predecir


def _entrenado():
    X = pd.DataFrame(np.random.default_rng(42).random((50, 2)), columns=["a", "b"])
    return X, make_pipeline(StandardScaler(), LinearRegression()).fit(X, X["a"] * 10 + X["b"])


def test_ida_y_vuelta(tmp_path):
    X, modelo = _entrenado()
    ruta = guardar_modelo(modelo, tmp_path / "m.pkl", ["a", "b"])
    np.testing.assert_allclose(predecir(ruta, X[["b", "a"]]), modelo.predict(X))
    paquete = cargar_modelo(ruta)
    assert paquete["target"] == "y_t15" and "sklearn" in paquete["versiones"]


def test_errores_claros(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar_modelo(tmp_path / "no.pkl")
    (tmp_path / "vacio.pkl").touch()
    with pytest.raises(ValueError, match="vacío"):
        cargar_modelo(tmp_path / "vacio.pkl")
    X, modelo = _entrenado()
    with pytest.raises(ValueError, match="Faltan"):
        predecir(guardar_modelo(modelo, tmp_path / "m.pkl", ["a", "b"]), X[["a"]])
