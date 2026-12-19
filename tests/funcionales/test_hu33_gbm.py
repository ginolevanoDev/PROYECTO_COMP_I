"""Pruebas de HU-33 (Modelo 2, Gradient Boosting) y HU-35 (importancia de variables)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from src.models import gbm
from src.utils.config_loader import ROOT


def _datos(n=600, semilla=0):
    rng = np.random.default_rng(semilla)
    X = pd.DataFrame({"f_a": rng.uniform(0, 10, n), "f_b": rng.uniform(0, 10, n),
                      "f_ruido": rng.normal(size=n), "f_park_kw_lag0": np.zeros(n)})
    y = 300 * X["f_a"] + 20 * X["f_b"] + rng.normal(scale=5, size=n)
    return X, y


CV = TimeSeriesSplit(n_splits=3, gap=3)


def test_modelo_sin_parada_temprana_y_con_semilla():
    X, y = _datos()
    X["f_park_kw_lag0"] = y.shift(1).fillna(0)
    m = gbm.crear_modelo(max_iter=10).fit(X, y)
    arboles = m.arboles_
    assert arboles.early_stopping is False and arboles.random_state == 42 and arboles.loss == "squared_error"
    assert list(m.feature_names_in_) == list(X.columns)


def test_el_modelo_incremental_suma_el_cambio_a_la_potencia_actual():
    rng = np.random.default_rng(1)
    base = rng.uniform(0, 20000, 800)
    X = pd.DataFrame({"f_park_kw_lag0": base, "f_park_kw_diff1": rng.normal(0, 100, 800)})
    y = base + 3 * X["f_park_kw_diff1"]
    m = gbm.crear_modelo(max_iter=200).fit(X[:600], y[:600])
    pred = m.predict(X[600:])
    np.testing.assert_allclose(pred - X["f_park_kw_lag0"][600:], m.arboles_.predict(X[600:]))
    # Fuera del rango de potencias visto al entrenar sigue siguiendo el nivel actual.
    lejos = pd.DataFrame({"f_park_kw_lag0": [50000.0], "f_park_kw_diff1": [0.0]})
    assert m.predict(lejos)[0] == pytest.approx(50000, abs=200)
    assert len(list(m.staged_predict(X[600:]))) == m.n_iter_
    with pytest.raises(ValueError):
        m.predict(X[600:].to_numpy())


def test_busqueda_reproducible_y_ordenada():
    X, y = _datos()
    a = gbm.buscar_hiperparametros(X, y, CV, n_iter=3)
    b = gbm.buscar_hiperparametros(X, y, CV, n_iter=3)
    assert a.cv_results_["params"] == b.cv_results_["params"]
    np.testing.assert_allclose(a.cv_results_["mean_test_score"], b.cv_results_["mean_test_score"])
    tabla = gbm.tabla_busqueda(a)
    assert len(tabla) == 3 and tabla["rmse_cv_media"].is_monotonic_increasing
    assert gbm.resumen_cv(a)["rmse_media"] == pytest.approx(tabla["rmse_cv_media"].iloc[0])


def test_curva_iteraciones_un_punto_por_arbol():
    X, y = _datos()
    curva = gbm.curva_iteraciones({"max_iter": 30}, X[:400], y[:400], X[400:], y[400:])
    assert len(curva) == 30
    assert curva["rmse_ajuste"].iloc[-1] < curva["rmse_ajuste"].iloc[0]


def test_curva_parametro_y_seleccion_por_k():
    X, y = _datos()
    curva = gbm.curva_parametro({"max_iter": 30, "max_leaf_nodes": 15}, "max_leaf_nodes", [7, 15], X, y, CV)
    assert list(curva["max_leaf_nodes"]) == ["7", "15"]
    ranking = pd.DataFrame({"variable": ["f_park_kw_lag0", "f_a", "f_b", "f_ruido"]})
    sel = gbm.seleccion_por_k({"max_iter": 30}, ranking, X, y, CV, ks=(2, None))
    assert list(sel["n_variables"]) == [2, 4]


def test_importancia_detecta_la_variable_util_y_la_inutil():
    X, y = _datos()
    modelo = gbm.crear_modelo(max_iter=100).fit(X[:400], y[:400])
    imp = gbm.importancia_permutacion(modelo, X[400:], y[400:], n_repeats=5)
    assert imp["variable"].iloc[0] == "f_a"
    assert imp.set_index("variable").loc["f_ruido", "aumento_rmse_kw"] < 5


def test_error_por_minuto():
    t = pd.date_range("2026-04-01", periods=24, freq="5min", tz="UTC")
    tabla = gbm.error_por_minuto(t, np.zeros(24), np.arange(24) % 12)
    assert list(tabla["minuto"]) == list(range(0, 60, 5))
    assert list(tabla["mae_kw"]) == list(range(12)) and (tabla["instantes"] == 2).all()


# --- Entregables reales: se comprueban si ya se ha ejecutado el notebook ---
PKL = ROOT / "models" / "modelo_2_gbm.pkl"
JSON_METRICAS = ROOT / "reports" / "metrics" / "modelo_2_gbm.json"
PREDICCIONES = ROOT / "reports" / "predictions" / "modelo_2_gbm.parquet"
DATASET = ROOT / "data" / "processed" / "dataset_modelado.parquet"
hay_entregables = pytest.mark.skipif(not (PKL.exists() and JSON_METRICAS.exists() and PREDICCIONES.exists()),
                                     reason="Falta ejecutar notebooks/modelo_2_gbm.ipynb")


@hay_entregables
def test_json_cumple_el_contrato_y_supera_a_la_persistencia():
    from src.models import evaluate as ev
    datos = json.loads(JSON_METRICAS.read_text(encoding="utf-8"))
    ev.guardar_metricas(datos, ROOT / "reports" / "metrics" / ".comprobacion_contrato.json")
    (ROOT / "reports" / "metrics" / ".comprobacion_contrato.json").unlink()
    assert datos["modelo"] == "modelo_2_gbm" and datos["skill_vs_persistencia"] > 0


@hay_entregables
@pytest.mark.skipif(not DATASET.exists(), reason="Falta dataset_modelado.parquet")
def test_el_pkl_carga_y_reproduce_las_predicciones_guardadas():
    from src.models.export import cargar_modelo, predecir
    paquete = cargar_modelo(PKL)
    datos = pd.read_parquet(DATASET)
    test = datos[datos["split"] == "test"]
    guardadas = pd.read_parquet(PREDICCIONES).query("split == 'test'")
    np.testing.assert_allclose(predecir(paquete, test), guardadas["y_pred"].to_numpy(), rtol=1e-9)
