import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.models import evaluate as ev


def test_metricas_caso_a_mano():
    # errores: +1000, -1000, 0; rampas (> 500 kW): solo la segunda fila
    m = ev.metricas([0, 10000, 10000], [1000, 9000, 10000], y_actual=[0, 0, 9500])
    assert m["rmse"] == pytest.approx(np.sqrt(2 / 3) * 1000)
    assert m["mae"] == pytest.approx(2000 / 3)
    assert m["sesgo"] == pytest.approx(0)
    assert m["r2"] == pytest.approx(0.97)
    assert m["mae_rampas"] == pytest.approx(1000)


def test_skill():
    assert ev.skill(137.5, 275) == pytest.approx(0.5)


def test_rechaza_nulos():
    with pytest.raises(ValueError):
        ev.metricas([1, np.nan], [1, 2])


def test_seis_figuras_y_top_errores(tmp_path):
    rng = np.random.default_rng(42)
    t = pd.date_range("2026-06-01", periods=1500, freq="5min", tz="UTC")
    y = pd.Series(rng.uniform(0, 20000, 1500), index=t)
    p = y.to_numpy() + rng.normal(0, 100, 1500)
    p[7] += 5000
    rutas = ev.graficos_regresion(y, p, "demo", tmp_path, ws100=rng.uniform(3, 12, 1500))
    assert len(rutas) == 6 and all(r.stat().st_size > 0 for r in rutas)
    assert ev.top_errores(y.to_frame("park_kw"), y, p, n=3).index[0] == t[7]


def test_json_contrato(tmp_path):
    split = dict(rmse=1.0, mae=1.0, r2=0.5, mae_rampas=2.0)
    datos = {"modelo": "x", "tipo": "desde cero", "hiperparametros": {}, "train": split, "test": split,
             "cv": {"rmse_media": 1.0, "rmse_std": 0.1}, "skill_vs_persistencia": 0.1,
             "tiempo_entrenamiento_s": 1.0, "tiempo_prediccion_ms": 1.0, "n_features": 3, "observaciones": ""}
    ev.guardar_metricas(datos, tmp_path / "x.json")
    (tmp_path / "split.json").write_text('{"corte": "2026-06-01"}')
    tabla = ev.cargar_metricas(tmp_path)
    assert list(tabla["modelo"]) == ["x"] and tabla["test.rmse"].iloc[0] == 1.0
    with pytest.raises(ValueError, match="cv"):
        ev.guardar_metricas({k: v for k, v in datos.items() if k != "cv"}, tmp_path / "y.json")


def test_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    t = pd.date_range("2026-06-01", periods=2, freq="5min", tz="UTC")
    ev.guardar_predicciones(t, [1, 2], [1, 3], "test", tmp_path / "x.parquet")
    assert list(pd.read_parquet(tmp_path / "x.parquet").columns) == ["timestamp", "y_true", "y_pred", "split"]
