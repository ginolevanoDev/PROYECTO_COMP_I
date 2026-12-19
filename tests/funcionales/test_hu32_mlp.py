"""Pruebas de HU-32 (RF-10): Modelo 1, MLP que predice el cambio de potencia en 15 minutos."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from src.models import mlp
from src.models.export import cargar_modelo, guardar_modelo, predecir


def _datos(n=600, semilla=0):
    """Serie suave con una tendencia local: y_t15 = potencia(t) + 3 * cambio de los últimos 5 min."""
    rng = np.random.default_rng(semilla)
    potencia = 15000 + np.cumsum(rng.normal(0, 40, n))
    diff1 = np.r_[0, np.diff(potencia)]
    X = pd.DataFrame({"f_park_kw_lag0": potencia, "f_park_kw_diff1": diff1,
                      "f_ruido": rng.normal(0, 1, n)})
    y = potencia + 3 * diff1
    return X, y


def test_predice_mejor_que_la_persistencia_y_en_kw():
    X, y = _datos()
    modelo = mlp.crear_modelo(hidden_layer_sizes=(16,), max_iter=300).fit(X.iloc[:500], y[:500])
    pred = modelo.predict(X.iloc[500:])
    rmse = np.sqrt(np.mean((pred - y[500:]) ** 2))
    persistencia = np.sqrt(np.mean((X["f_park_kw_lag0"].iloc[500:] - y[500:]) ** 2))
    assert pred.shape == (100,)
    assert 10000 < pred.mean() < 20000          # en kW, no en unidades escaladas
    assert rmse < 0.5 * persistencia


def test_el_escalado_va_dentro_del_modelo():
    X, y = _datos()
    modelo = mlp.crear_modelo(max_iter=50).fit(X, y)
    assert modelo.escalador_x_.mean_[0] == pytest.approx(X["f_park_kw_lag0"].mean())
    assert modelo.escala_y_ > 0
    # Reordenar columnas no cambia la predicción: se seleccionan por nombre.
    assert np.allclose(modelo.predict(X[X.columns[::-1]]), modelo.predict(X))


def test_reproducible_con_la_misma_semilla():
    X, y = _datos()
    a = mlp.crear_modelo(max_iter=30).fit(X, y).predict(X)
    b = mlp.crear_modelo(max_iter=30).fit(X, y).predict(X)
    assert np.array_equal(a, b)


def test_objetivo_nivel_y_errores():
    X, y = _datos()
    nivel = mlp.crear_modelo(objetivo="nivel", max_iter=30).fit(X, y)
    assert np.isfinite(nivel.predict(X)).all()
    with pytest.raises(ValueError):
        mlp.crear_modelo().fit(X.drop(columns="f_park_kw_lag0"), y)
    with pytest.raises(ValueError):
        mlp.crear_modelo(objetivo="otro").fit(X, y)


def test_curva_por_epocas():
    X, y = _datos()
    curva = mlp.crear_modelo().entrenar_por_epocas(X.iloc[:400], y[:400], X.iloc[400:], y[400:], n_epocas=5)
    assert list(curva["epoca"]) == [1, 2, 3, 4, 5]
    assert (curva[["rmse_ajuste", "rmse_validacion"]] > 0).all().all()


def test_busqueda_y_resumen():
    X, y = _datos(n=300)
    busqueda = mlp.buscar_hiperparametros(X, y, TimeSeriesSplit(n_splits=2, gap=3), n_iter=2, n_jobs=1)
    tabla = mlp.tabla_busqueda(busqueda)
    assert len(tabla) == 2 and tabla["rmse_cv_media"].is_monotonic_increasing
    assert set(mlp.resumen_cv(busqueda)) == {"rmse_media", "rmse_std"}
    assert isinstance(mlp.hiperparametros_json({"hidden_layer_sizes": (64, 32)})["hidden_layer_sizes"], list)


def test_exportacion_y_carga(tmp_path):
    X, y = _datos()
    modelo = mlp.crear_modelo(max_iter=30).fit(X, y)
    ruta = guardar_modelo(modelo, tmp_path / "modelo_1_mlp.pkl", list(X.columns))
    assert np.allclose(predecir(cargar_modelo(ruta), X), modelo.predict(X))
