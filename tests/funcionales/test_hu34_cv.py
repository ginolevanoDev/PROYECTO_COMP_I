"""Pruebas de HU-34 / RD-03: validación cruzada temporal para ajustar hiperparámetros."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, TimeSeriesSplit

from src.models.split import (cv_temporal, datos_train, describir_folds, dividir_train_test,
                              validacion_final)


def _modelado(n=1000):
    """Imita dataset_modelado: una fila por instante, columna `split` como la pone HU-71."""
    datos = pd.DataFrame({"timestamp": pd.date_range("2026-04-01", periods=n, freq="5min", tz="UTC"),
                          "f_x": np.arange(n, dtype=float), "y_t15": np.arange(n, dtype=float)})
    train, test = dividir_train_test(datos)
    datos["split"] = None
    datos.loc[datos["timestamp"].isin(train["timestamp"]), "split"] = "train"
    datos.loc[datos["timestamp"].isin(test["timestamp"]), "split"] = "test"
    return datos.dropna(subset=["split"])


def _folds(train):
    return [(train["timestamp"].iloc[a], train["timestamp"].iloc[v]) for a, v in cv_temporal().split(train)]


def test_es_timeseriessplit_de_5_folds_con_hueco_3_y_no_kfold():
    cv = cv_temporal()
    assert isinstance(cv, TimeSeriesSplit) and not isinstance(cv, KFold)
    assert cv.get_n_splits() == 5 and cv.gap == 3


def test_en_cada_fold_la_validacion_es_posterior_con_mas_de_15_min_de_hueco():
    for ajuste, validacion in _folds(datos_train(_modelado())):
        assert ajuste.max() < validacion.min()
        assert validacion.min() - ajuste.max() > pd.Timedelta(minutes=15)


def test_no_es_aleatorio():
    train = datos_train(_modelado())
    assert [(list(a), list(v)) for a, v in cv_temporal().split(train)] == \
           [(list(a), list(v)) for a, v in cv_temporal().split(train)]


def test_ningun_instante_de_test_entra_en_los_folds():
    datos = _modelado()
    train = datos_train(datos)
    inicio_test = datos.loc[datos["split"] == "test", "timestamp"].min()
    assert (train["split"] == "train").all()
    for ajuste, validacion in _folds(train):
        assert ajuste.max() < inicio_test and validacion.max() < inicio_test


def test_datos_train_exige_la_columna_split_y_ordena():
    with pytest.raises(KeyError):
        datos_train(pd.DataFrame({"timestamp": []}))
    desordenado = _modelado().sample(frac=1, random_state=1)
    assert datos_train(desordenado)["timestamp"].is_monotonic_increasing


def test_validacion_final_es_el_ultimo_15_por_ciento_con_hueco():
    train = datos_train(_modelado())
    ajuste, validacion = validacion_final(train)
    assert ajuste["timestamp"].max() + pd.Timedelta(minutes=15) < validacion["timestamp"].min()
    assert validacion["timestamp"].max() == train["timestamp"].max()
    assert len(validacion) == pytest.approx(0.15 * len(train), abs=2)


def test_describir_folds_guarda_el_json(tmp_path):
    train = datos_train(_modelado())
    ruta = tmp_path / "cv_folds.json"
    folds = describir_folds(train, ruta=ruta)
    guardado = json.loads(ruta.read_text(encoding="utf-8"))
    assert len(folds) == len(guardado["folds"]) == 5
    assert guardado["metodo"] == "TimeSeriesSplit" and guardado["gap"] == 3
    assert all(f["hueco_min"] > 15 for f in folds)
    assert sum(f["filas_validacion"] for f in folds) < len(train)
