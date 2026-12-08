"""Pruebas de HU-71: dataset de modelado con una fila por instante."""
import numpy as np
import pandas as pd
import pytest

from src.feature.build import OBJETIVOS, PROHIBIDAS, agregar_por_instante, construir_dataset_modelado
from src.utils.config_loader import load_config


def _etl(n=300, estaciones=("A", "B", "C")):
    """Imita dataset_5min: una fila por estación e instante; parque y ERA5 iguales en todas."""
    ts = pd.date_range("2026-04-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(0)
    park = 15000 + np.cumsum(rng.normal(0, 50, n))
    filas = []
    for i, est in enumerate(estaciones):
        filas.append(pd.DataFrame({
            "timestamp": ts, "station_id": est, "park_kw": park, "ws100_ms": park / 1500,
            "u100": -10.0, "v100": 1.0, "i10fg": 12.0, "demanda_kw": 120000.0,
            "wind_speed_kmh": 20.0 + i, "uv_index": float(i), "humidity_pct": 70.0,
            "ws_buje_ms": 11.0, "park_kw_curva": park * 1.3, "kw_por_turbina": park / 10, "rho": 1.18,
            "temperature_c": 29.0, "pressure_hpa": 1015.0,
        }))
    return pd.concat(filas, ignore_index=True)


def test_agrega_a_una_fila_por_instante():
    agregado = agregar_por_instante(_etl())
    assert len(agregado) == 300 and agregado.index.is_unique
    assert (agregado["n_estaciones"] == 3).all()
    assert (agregado["ws_estaciones_kmh"] == 21.0).all()  # media de 20, 21 y 22


def test_falla_si_la_potencia_no_es_igual_en_todas_las_estaciones():
    datos = _etl()
    datos.loc[0, "park_kw"] += 1
    with pytest.raises(ValueError):
        agregar_por_instante(datos)


def test_los_huecos_quedan_como_nan_y_no_como_saltos():
    datos = _etl()
    datos = datos[datos["timestamp"] != datos["timestamp"].iloc[100]]
    agregado = agregar_por_instante(datos)
    assert len(agregado) == 300 and agregado["park_kw"].isna().sum() == 1


def test_cumple_el_contrato_de_ep07():
    datos, resumen = construir_dataset_modelado(load_config(), df=_etl())
    features = [c for c in datos if c.startswith("f_")]
    assert datos["timestamp"].is_unique and str(datos["timestamp"].dt.tz) == "UTC"
    assert set(OBJETIVOS) <= set(datos.columns)
    assert datos[features + OBJETIVOS].notna().all().all()
    assert set(datos["split"]) == {"train", "test"}
    assert resumen["filas_train"] == (datos["split"] == "train").sum()
    tr, te = datos[datos["split"] == "train"], datos[datos["split"] == "test"]
    assert tr["timestamp"].max() + pd.Timedelta(minutes=15) < te["timestamp"].min()
    # y_t15 en t es la potencia de t + 15 min.
    p = datos.set_index("timestamp")["park_kw"]
    t = datos["timestamp"].iloc[50]
    assert datos.set_index("timestamp").loc[t, "y_t15"] == p.loc[t + pd.Timedelta(minutes=15)]


def test_sin_variables_prohibidas_ni_poco_fiables():
    datos, _ = construir_dataset_modelado(load_config(), df=_etl())
    texto = " ".join(datos.columns)
    for prohibida in [*PROHIBIDAS, "temperature_c", "pressure_hpa"]:
        assert prohibida not in texto


@pytest.mark.skipif(not (load_config()["paths"]["processed"] / "dataset_5min.parquet").exists(),
                    reason="Ejecuta antes python scripts/run_pipeline.py")
def test_dataset_real():
    datos, _ = construir_dataset_modelado(load_config())
    assert 25000 < len(datos) < 27000
    assert datos["timestamp"].diff().dropna().min() == pd.Timedelta(minutes=5)
    te = datos[datos["split"] == "test"]
    persistencia = np.sqrt(np.mean((te["y_t15"] - te["f_park_kw_lag0"]) ** 2))
    assert 200 < persistencia < 350  # referencia HU-31: 275 kW
