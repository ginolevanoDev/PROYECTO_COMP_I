"""Pruebas de HU-28 / RF-07: variables objetivo desplazadas a t+5, t+10, t+15 y t+20."""
import logging

import numpy as np
import pandas as pd
import pytest

from src.feature.targets import crear_objetivos, eliminar_sin_objetivo, objetivo_principal
from src.utils.config_loader import ROOT


def _serie(n=24, inicio="2026-04-01 10:00"):
    """Una fila por instante cada 5 min; la potencia vale 100 * posición para reconocerla."""
    idx = pd.date_range(inicio, periods=n, freq="5min", tz="UTC", name="timestamp")
    return pd.DataFrame({"park_kw": np.arange(n, dtype=float) * 100}, index=idx)


def test_objetivo_principal_es_t15_segun_config():
    assert objetivo_principal() == "y_t15"


def test_crea_los_cuatro_objetivos():
    out = crear_objetivos(_serie())
    assert {"y_t5", "y_t10", "y_t15", "y_t20"} <= set(out.columns)


def test_y_t15_es_la_potencia_15_minutos_despues():
    out = crear_objetivos(_serie())
    # Comprobación manual de una muestra: a las 10:00 el objetivo es la potencia de las 10:15.
    assert out.loc["2026-04-01 10:00", "y_t15"] == out.loc["2026-04-01 10:15", "park_kw"] == 300
    assert out.loc["2026-04-01 10:00", "y_t5"] == 100
    assert out.loc["2026-04-01 10:00", "y_t20"] == 400
    # Y en todos los instantes con futuro disponible.
    for t in out.index[:-3]:
        assert out.loc[t, "y_t15"] == out.loc[t + pd.Timedelta(minutes=15), "park_kw"]


def test_las_ultimas_filas_no_tienen_objetivo():
    out = crear_objetivos(_serie(n=10))
    assert out["y_t15"].iloc[-3:].isna().all()
    assert out["y_t15"].iloc[:-3].notna().all()


def test_hueco_artificial_da_nan_y_no_un_valor_posterior():
    df = _serie().drop(pd.Timestamp("2026-04-01 10:15", tz="UTC"))
    out = crear_objetivos(df)
    # Sin reindexar, "3 filas más abajo" serían las 10:20 y daría 400 en vez de NaN.
    assert np.isnan(out.loc["2026-04-01 10:00", "y_t15"])
    # Los demás instantes siguen apuntando exactamente a t+15.
    assert out.loc["2026-04-01 10:05", "y_t15"] == 400
    # No se añaden filas: el instante que falta sigue sin estar.
    assert len(out) == len(df)


def test_no_modifica_la_entrada():
    df = _serie()
    copia = df.copy()
    crear_objetivos(df)
    pd.testing.assert_frame_equal(df, copia)


def test_eliminar_sin_objetivo_registra_el_recuento(caplog):
    out = crear_objetivos(_serie(n=20))
    with caplog.at_level(logging.INFO):
        limpio = eliminar_sin_objetivo(out)
    assert len(limpio) == 17
    assert limpio["y_t15"].notna().all()
    assert "Eliminadas 3 filas sin objetivo y_t15" in caplog.text


@pytest.mark.parametrize(
    "df, kwargs, error",
    [
        (_serie(), {"horizontes_min": (7,)}, ValueError),
        (_serie(), {"columna": "no_existe"}, KeyError),
        (_serie().tz_localize(None), {}, ValueError),
        (pd.concat([_serie(3), _serie(3)]), {}, ValueError),
        (_serie().reset_index(), {}, ValueError),
    ],
    ids=["horizonte_no_multiplo", "columna_inexistente", "sin_zona_horaria", "instantes_repetidos", "sin_indice_temporal"],
)
def test_errores_claros(df, kwargs, error):
    with pytest.raises(error):
        crear_objetivos(df, **kwargs)


DATASET = ROOT / "data" / "processed" / "dataset_5min.parquet"


@pytest.mark.skipif(not DATASET.exists(), reason="Falta dataset_5min.parquet: ejecuta scripts/run_pipeline.py")
def test_muestra_del_dataset_real():
    datos = pd.read_parquet(DATASET)
    if "timestamp" not in datos.columns:
        datos = datos.reset_index()
    if not {"timestamp", "park_kw"} <= set(datos.columns):
        pytest.skip("dataset_5min.parquet con formato antiguo: regenéralo con scripts/run_pipeline.py")
    parque = datos[["timestamp", "park_kw"]].drop_duplicates("timestamp").set_index("timestamp").sort_index()
    out = crear_objetivos(parque)
    muestra = out.dropna(subset=["y_t15"]).sample(20, random_state=42)
    for t, fila in muestra.iterrows():
        assert fila["y_t15"] == parque.loc[t + pd.Timedelta(minutes=15), "park_kw"]
