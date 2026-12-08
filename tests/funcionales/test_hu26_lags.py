"""Pruebas de HU-26 / RF-06: lags, ventanas y diferencias sin fuga de información."""
import numpy as np
import pandas as pd
import pytest

from src.feature import lag_features as lf


def _serie(n=30):
    idx = pd.date_range("2026-04-01 00:00", periods=n, freq="5min", tz="UTC", name="timestamp")
    return pd.DataFrame({"park_kw": np.arange(n, dtype=float) * 10, "ws100_ms": np.arange(n, dtype=float) + 5,
                         "u100": -10.0, "v100": 0.0}, index=idx)


def test_lag_k_en_t_es_el_valor_en_t_menos_k():
    out = lf.añadir_lags(_serie(), ["park_kw"], pasos=(1, 3, 12))
    t = out.index[20]
    assert out.loc[t, "f_park_kw_lag0"] == out.loc[t, "park_kw"]
    assert out.loc[t, "f_park_kw_lag1"] == out.loc[t - pd.Timedelta(minutes=5), "park_kw"]
    assert out.loc[t, "f_park_kw_lag3"] == out.loc[t - pd.Timedelta(minutes=15), "park_kw"]
    assert out.loc[t, "f_park_kw_lag12"] == out.loc[t - pd.Timedelta(minutes=60), "park_kw"]
    assert out["f_park_kw_lag12"].iloc[:12].isna().all()


def test_ventanas_y_diferencias():
    out = lf.añadir_diferencias(lf.añadir_ventanas(_serie(), ["park_kw"], ventanas=(3,)), columnas=("park_kw",))
    t = out.index[10]
    ultimos = out["park_kw"].iloc[8:11]
    assert out.loc[t, "f_park_kw_media3"] == pytest.approx(ultimos.mean())
    assert out.loc[t, "f_park_kw_std3"] == pytest.approx(ultimos.std())
    assert out.loc[t, "f_park_kw_rango3"] == pytest.approx(ultimos.max() - ultimos.min())
    assert out.loc[t, "f_park_kw_diff1"] == 10
    assert out.loc[t, "f_park_kw_diff3"] == 30
    assert out["f_park_kw_media3"].iloc[:2].isna().all()


def test_sin_fuga_cambiar_el_futuro_no_cambia_las_features():
    base = _serie()
    alterada = base.copy()
    alterada.iloc[21:, alterada.columns.get_loc("park_kw")] = -999.0  # todo lo posterior a t = índice 20

    def features(df):
        out = lf.añadir_diferencias(lf.añadir_ventanas(lf.añadir_lags(df, ["park_kw"]), ["park_kw"]))
        return out[[c for c in out if c.startswith("f_")]]

    pd.testing.assert_frame_equal(features(base).iloc[:21], features(alterada).iloc[:21])


def test_direccion_del_viento_en_seno_y_coseno():
    out = lf.añadir_direccion_viento(_serie(3))  # u = -10, v = 0: viento del este (90°)
    assert out["f_wdir100_sin"].iloc[0] == pytest.approx(1.0)
    assert out["f_wdir100_cos"].iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_rechaza_indices_no_validos():
    df = _serie()
    with pytest.raises(ValueError):
        lf.añadir_lags(pd.concat([df, df.iloc[[0]]]), ["park_kw"])
    with pytest.raises(ValueError):
        lf.añadir_lags(df.drop(df.index[5]), ["park_kw"])  # hueco sin reindexar
    with pytest.raises(ValueError):
        lf.añadir_lags(df.reset_index(), ["park_kw"])
