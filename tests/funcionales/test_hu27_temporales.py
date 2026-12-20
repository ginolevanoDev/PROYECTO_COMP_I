"""Pruebas de HU-27 / RF-06: variables de calendario y radiación (proxy UV)."""
import numpy as np
import pandas as pd
import pytest

from src.feature.temporales import añadir_temporales
from src.utils.config_loader import ROOT


def _agregado(inicio_utc="2026-04-01 04:00", n=12 * 24 * 7, uv=1.0):
    """Imita el dataset agregado de HU-71: una fila por instante cada 5 min, índice en UTC."""
    idx = pd.date_range(inicio_utc, periods=n, freq="5min", tz="UTC", name="timestamp")
    return pd.DataFrame({"uv_index": uv}, index=idx)


def _fila(out, utc):
    return out.loc[pd.Timestamp(utc, tz="UTC")]


def test_medianoche_local_da_seno_0_y_coseno_1():
    # Aruba es UTC-4 todo el año: las 00:00 locales son las 04:00 UTC.
    fila = _fila(añadir_temporales(_agregado()), "2026-04-01 04:00")
    assert fila["f_hora_sin"] == pytest.approx(0, abs=1e-12)
    assert fila["f_hora_cos"] == pytest.approx(1)


def test_seis_de_la_manana_local_da_seno_1():
    fila = _fila(añadir_temporales(_agregado()), "2026-04-01 10:00")
    assert fila["f_hora_sin"] == pytest.approx(1)
    assert fila["f_hora_cos"] == pytest.approx(0, abs=1e-12)


def test_las_23_55_y_las_00_00_quedan_juntas():
    out = añadir_temporales(_agregado())
    a, b = _fila(out, "2026-04-02 03:55"), _fila(out, "2026-04-02 04:00")  # 23:55 y 00:00 locales
    distancia = np.hypot(a["f_hora_sin"] - b["f_hora_sin"], a["f_hora_cos"] - b["f_hora_cos"])
    assert distancia < 0.03


def test_fin_de_semana_en_hora_local():
    out = añadir_temporales(_agregado())
    # El sábado 04/04 a las 02:00 UTC todavía es viernes 03/04 a las 22:00 en Aruba.
    viernes_noche = _fila(out, "2026-04-04 02:00")
    assert viernes_noche["f_dia_semana"] == 4 and viernes_noche["f_fin_de_semana"] == 0
    sabado = _fila(out, "2026-04-04 16:00")
    assert sabado["f_dia_semana"] == 5 and sabado["f_fin_de_semana"] == 1
    domingo = _fila(out, "2026-04-05 16:00")
    assert domingo["f_dia_semana"] == 6 and domingo["f_fin_de_semana"] == 1
    lunes = _fila(out, "2026-04-06 16:00")
    assert lunes["f_dia_semana"] == 0 and lunes["f_fin_de_semana"] == 0


def test_uv_medio_nunca_negativo_y_sin_cambiar_los_validos():
    df = _agregado(n=4)
    df["uv_index"] = [-0.5, 0.0, 3.2, np.nan]
    out = añadir_temporales(df)
    assert out["f_uv_medio"].iloc[:3].tolist() == [0.0, 0.0, 3.2]
    assert np.isnan(out["f_uv_medio"].iloc[3])  # un hueco sigue siendo hueco
    assert (out["f_uv_medio"].dropna() >= 0).all()


def test_no_modifica_la_entrada():
    df = _agregado()
    copia = df.copy()
    añadir_temporales(df)
    pd.testing.assert_frame_equal(df, copia)


def test_errores_claros():
    with pytest.raises(KeyError):
        añadir_temporales(_agregado().rename(columns={"uv_index": "otra"}))
    with pytest.raises(ValueError):
        añadir_temporales(_agregado().tz_localize(None))


DATASET = ROOT / "data" / "processed" / "dataset_modelado.parquet"


@pytest.mark.skipif(not DATASET.exists(), reason="Falta dataset_modelado.parquet: ejecuta scripts/run_pipeline.py")
def test_coincide_con_el_dataset_de_modelado():
    datos = pd.read_parquet(DATASET).set_index("timestamp")
    recalculado = añadir_temporales(datos.assign(uv_index=datos["f_uv_medio"]))
    for col in ["f_hora_sin", "f_hora_cos", "f_dia_semana", "f_fin_de_semana", "f_uv_medio"]:
        np.testing.assert_allclose(recalculado[col].to_numpy(float), datos[col].to_numpy(float))
    assert (datos["f_uv_medio"] >= 0).all()
