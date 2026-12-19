"""Pruebas de HU-30 / RF-09: división cronológica 80/20 sin solapamiento."""
import json

import pandas as pd
import pytest

from src.models.split import dividir_train_test, guardar_split, resumen_split


def _instantes(n=100):
    return pd.DataFrame({"timestamp": pd.date_range("2026-04-01", periods=n, freq="5min", tz="UTC"),
                         "park_kw": range(n)})


def test_80_20_cronologico_y_con_hueco_de_15_min():
    train, test = dividir_train_test(_instantes())
    assert len(test) == 20
    assert len(train) == 80 - 3  # 3 instantes de 5 min forman el hueco
    assert train["timestamp"].max() + pd.Timedelta(minutes=15) < test["timestamp"].min()
    assert train["timestamp"].is_monotonic_increasing and test["timestamp"].is_monotonic_increasing
    assert not set(train["timestamp"]) & set(test["timestamp"])


def test_no_es_aleatorio_ni_depende_del_orden_de_entrada():
    datos = _instantes()
    a, _ = dividir_train_test(datos)
    b, _ = dividir_train_test(datos.sample(frac=1, random_state=1))
    assert list(a["timestamp"]) == list(b["timestamp"])


def test_funciona_con_varias_estaciones_por_instante():
    datos = pd.concat([_instantes().assign(station_id="A"), _instantes().assign(station_id="B")])
    train, test = dividir_train_test(datos)
    assert set(train["station_id"]) == set(test["station_id"]) == {"A", "B"}
    assert train["timestamp"].max() < test["timestamp"].min()


def test_resumen_y_json(tmp_path):
    train, test = dividir_train_test(_instantes())
    resumen = resumen_split(train, test)
    ruta = guardar_split(resumen, tmp_path / "split.json")
    leido = json.loads(ruta.read_text(encoding="utf-8"))
    assert leido["filas_train"] == len(train) and leido["filas_test"] == len(test)
    assert pd.Timestamp(leido["fecha_corte"]) == test["timestamp"].min()


def test_errores():
    with pytest.raises(KeyError):
        dividir_train_test(_instantes().drop(columns="timestamp"))
    with pytest.raises(ValueError):
        dividir_train_test(_instantes(1))
