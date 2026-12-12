import numpy as np
import pandas as pd
import pytest

from src.models import comparar as cmp
from src.models import evaluate as ev


def _json(nombre, tipo, rmse_train, rmse_test, skill, cv_std=5.0, t_train=1.0, hiper=None):
    split = lambda r: {"rmse": r, "mae": r * 0.7, "r2": 0.99, "mae_rampas": r * 1.5}
    return {"modelo": nombre, "tipo": tipo, "hiperparametros": hiper or {"alpha": 1.0},
            "train": split(rmse_train), "test": split(rmse_test),
            "cv": {"rmse_media": rmse_train * 1.05, "rmse_std": cv_std},
            "skill_vs_persistencia": skill, "tiempo_entrenamiento_s": t_train,
            "tiempo_prediccion_ms": 20.0, "n_features": 55, "observaciones": "x|y"}


@pytest.fixture
def carpeta(tmp_path):
    m = tmp_path / "metrics"
    ev.guardar_metricas(_json("persistencia", "referencia", 270, 275, 0.0), m / "persistencia.json")
    ev.guardar_metricas(_json("mlp", "red neuronal", 90, 140, 0.49, cv_std=12, t_train=60,
                              hiper={"capas": "64-32", "lr": 0.01}), m / "mlp.json")
    ev.guardar_metricas(_json("gbm", "árboles", 80, 100, 0.64, cv_std=4, t_train=20), m / "gbm.json")
    ev.guardar_metricas(_json("malo", "otro", 50, 300, -0.09), m / "malo.json")
    (m / "split.json").write_text("{}")  # no es de modelo: se ignora
    pk = tmp_path / "models"
    pk.mkdir()
    (pk / "gbm.pkl").write_bytes(b"0" * 2_000_000)
    return tmp_path


def test_tabla_columnas_y_calculos(carpeta):
    t = cmp.tabla_comparativa(carpeta / "metrics", carpeta / "models")
    assert list(t.columns) == cmp.COLUMNAS_TABLA
    assert len(t) == 4  # split.json no cuenta
    g = t.set_index("modelo").loc["gbm"]
    assert g["gap_rmse"] == pytest.approx(20)
    assert g["gap_pct"] == pytest.approx(25)
    assert g["pkl_mb"] == pytest.approx(2.0)
    assert np.isnan(t.set_index("modelo").loc["mlp", "pkl_mb"])
    assert "capas=64-32" in t.set_index("modelo").loc["mlp", "configuracion"]
    assert t["rmse_test"].is_monotonic_increasing


def test_tabla_sin_modelos(tmp_path):
    with pytest.raises(ValueError):
        cmp.tabla_comparativa(tmp_path, tmp_path)


def test_markdown(carpeta):
    md = cmp.a_markdown(cmp.tabla_comparativa(carpeta / "metrics", carpeta / "models"))
    lineas = md.splitlines()
    assert lineas[0].startswith("| modelo |") and set(lineas[1]) <= set("|-")
    assert "–" in md          # NaN del tamaño del pkl
    assert "x/y" in md        # el | de las observaciones no rompe la tabla


def test_ranking_excluye_persistencia_y_perdedores(carpeta):
    t = cmp.tabla_comparativa(carpeta / "metrics", carpeta / "models")
    r = cmp.ranking(t)
    assert set(r["modelo"]) == {"mlp", "gbm"}
    assert cmp.sugerir_ganador(t) == "gbm"


def test_sin_ganador_si_nadie_supera_persistencia(tmp_path):
    ev.guardar_metricas(_json("persistencia", "referencia", 270, 275, 0.0), tmp_path / "p.json")
    ev.guardar_metricas(_json("malo", "otro", 50, 300, -0.09), tmp_path / "m.json")
    assert cmp.sugerir_ganador(cmp.tabla_comparativa(tmp_path, tmp_path)) is None


def _pred(valores, ts):
    return pd.DataFrame({"timestamp": ts, "y_true": valores[0], "y_pred": valores[1]})


def test_alinear_y_dias():
    ts = pd.date_range("2026-06-12", periods=288 * 4, freq="5min", tz="UTC")
    y = np.sin(np.linspace(0, 40, len(ts))) * 1000 + 2000
    y[300] += 3000  # una rampa fuerte el segundo día
    a = _pred((y, y + 1), ts)
    b = _pred((y, y - 1), ts[::1]).iloc[10:]  # a b le faltan 10 instantes
    al = cmp.alinear_predicciones({"a": a, "b": b})
    assert list(al.columns) == ["y_true", "a", "b"] and len(al) == len(ts) - 10
    dias = cmp.dias_representativos(al)
    assert dias["rampa"] == pd.Timestamp("2026-06-13", tz="UTC")
    assert set(dias) == {"rampa", "tipico", "tranquilo"}


def test_alinear_y_true_distinto():
    ts = pd.date_range("2026-06-12", periods=50, freq="5min", tz="UTC")
    y = np.arange(50.0)
    with pytest.raises(ValueError, match="y_true distinto"):
        cmp.alinear_predicciones({"a": _pred((y, y), ts), "b": _pred((y + 5, y), ts)})


def test_cargar_predicciones_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    ts = pd.date_range("2026-06-12", periods=10, freq="5min", tz="UTC")
    ev.guardar_predicciones(ts, np.arange(10.0), np.arange(10.0) + 1, ["train"] * 4 + ["test"] * 6,
                            tmp_path / "gbm.parquet")
    p = cmp.cargar_predicciones(tmp_path)
    assert list(p) == ["gbm"] and len(p["gbm"]) == 6
