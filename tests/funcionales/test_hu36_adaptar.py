"""HU-36: adaptación de la persistencia y de la LSTM al contrato de EP-07."""
import numpy as np
import pandas as pd
import pytest

from src.models import comparar as cmp
from src.models import evaluate as ev
from src.models.adaptar_resultados import lstm_a_contrato, persistencia_contrato


@pytest.fixture
def dataset():
    rng = np.random.default_rng(0)
    n = 400
    t = pd.date_range("2026-06-01", periods=n, freq="5min", tz="UTC")
    potencia = 10000 + 3000 * np.sin(np.arange(n) / 20) + rng.normal(0, 50, n)
    return pd.DataFrame({
        "timestamp": t, "split": ["train"] * 300 + ["test"] * 100,
        "f_park_kw_lag0": potencia,
        "y_t15": np.r_[potencia[3:], [potencia[-1]] * 3],
    })


@pytest.fixture
def lstm(dataset):
    test = dataset[dataset["split"] == "test"].reset_index(drop=True)
    rng = np.random.default_rng(1)
    tabla = pd.DataFrame({
        "timestamp_objetivo": test["timestamp"] + pd.Timedelta(minutes=15),
        "real_kw": test["y_t15"], "lstm_kw": test["y_t15"] + rng.normal(0, 100, len(test)),
        "persistencia_kw": test["f_park_kw_lag0"], "residuo_kw": 0.0,
    })
    resultado = {
        "configuracion": {"ventana": 12, "unidades": 32, "capas": 1, "lr": 0.001, "batch_size": 128},
        "mejor_epoca": 75, "tiempo_entrenamiento_s": 118.3,
        "metricas_ajuste": {"mae_kw": 66.9, "rmse_kw": 109.6, "r2": 0.9997},
        "metricas_validacion": {"mae_kw": 96.1, "rmse_kw": 144.7, "r2": 0.9986},
    }
    return resultado, tabla


def test_persistencia_cumple_el_contrato(dataset, tmp_path):
    datos, preds = persistencia_contrato(dataset)
    ev.guardar_metricas(datos, tmp_path / "persistencia.json")  # valida las claves
    test = dataset[dataset["split"] == "test"]
    esperado = np.sqrt(np.mean((test["y_t15"] - test["f_park_kw_lag0"]) ** 2))
    assert datos["test"]["rmse"] == pytest.approx(esperado)
    assert datos["skill_vs_persistencia"] == 0.0
    assert list(preds.columns) == ["timestamp", "y_true", "y_pred", "split"]
    assert len(preds) == len(dataset)


def test_persistencia_pide_las_columnas_necesarias(dataset):
    with pytest.raises(ValueError, match="faltan columnas"):
        persistencia_contrato(dataset.drop(columns=["f_park_kw_lag0"]))


def test_lstm_cumple_el_contrato_y_recoloca_el_instante(dataset, lstm, tmp_path):
    resultado, tabla = lstm
    rmse_pers = persistencia_contrato(dataset)[0]["test"]["rmse"]
    datos, preds = lstm_a_contrato(resultado, tabla, dataset, rmse_pers)
    ev.guardar_metricas(datos, tmp_path / "modelo_3_lstm.json")
    # El instante del contrato es el de la predicción (t), no el del objetivo (t + 15 min).
    assert preds["timestamp"].iloc[0] == dataset[dataset["split"] == "test"]["timestamp"].iloc[0]
    assert (preds["split"] == "test").all() and len(preds) == len(tabla)
    assert datos["test"]["rmse"] == pytest.approx(np.sqrt(np.mean((preds["y_true"] - preds["y_pred"]) ** 2)))
    assert datos["skill_vs_persistencia"] == pytest.approx(1 - datos["test"]["rmse"] / rmse_pers)
    assert datos["train"]["rmse"] == 109.6 and datos["train"]["mae_rampas"] is None
    assert datos["cv"]["rmse_media"] is None and datos["tiempo_prediccion_ms"] is None


def test_lstm_detecta_un_real_distinto_al_del_dataset(dataset, lstm):
    resultado, tabla = lstm
    tabla = tabla.assign(real_kw=tabla["real_kw"] + 5)
    with pytest.raises(ValueError, match="no coincide con y_t15"):
        lstm_a_contrato(resultado, tabla, dataset, 100.0)


def test_lstm_detecta_instantes_que_no_estan_en_el_dataset(dataset, lstm):
    resultado, tabla = lstm
    tabla = tabla.assign(timestamp_objetivo=tabla["timestamp_objetivo"] + pd.Timedelta(days=30))
    with pytest.raises(ValueError, match="no están en dataset_modelado"):
        lstm_a_contrato(resultado, tabla, dataset, 100.0)


def test_la_tabla_comparativa_acepta_un_modelo_sin_cv_ni_tiempo_de_prediccion(dataset, lstm, tmp_path):
    resultado, tabla = lstm
    pers, _ = persistencia_contrato(dataset)
    datos, _ = lstm_a_contrato(resultado, tabla, dataset, pers["test"]["rmse"])
    otro = dict(datos, modelo="otro", hiperparametros={"a": 1}, cv={"rmse_media": 90.0, "rmse_std": 5.0},
                tiempo_prediccion_ms=3.0, n_features=55)
    otro.pop("archivo_modelo")
    for d in (pers, datos, otro):
        ev.guardar_metricas(d, tmp_path / f"{d['modelo']}.json")
    (tmp_path / "modelos").mkdir()
    (tmp_path / "modelos" / "lstm_final.pkl").write_bytes(b"x" * 2000)

    t = cmp.tabla_comparativa(tmp_path, tmp_path / "modelos")
    fila = t[t["modelo"] == "modelo_3_lstm"].iloc[0]
    assert fila["pkl_mb"] == pytest.approx(0.002)  # busca archivo_modelo, no <modelo>.pkl
    assert np.isnan(fila["cv_rmse_std"])
    r = cmp.ranking(t)
    assert set(r["modelo"]) == {"modelo_3_lstm", "otro"} and not r["media_posiciones"].isna().any()
