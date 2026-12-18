
import pandas as pd
import pytest

from src.models.persistence import (
    obtener_potencia_unica,
    crear_predicciones_persistencia
)


def test_eliminar_potencias_duplicadas():
    """Comprueba que solo haya una potencia por instante."""

    df = pd.DataFrame({
        "timestamp": [
            "2026-04-01 02:00:00",
            "2026-04-01 02:00:00",
            "2026-04-01 02:05:00"
        ],
        "park_kw": [1000, 1000, 1100]
    })

    resultado = obtener_potencia_unica(df)

    assert len(resultado) == 2


def test_prediccion_a_15_minutos():
    """Comprueba que la predicción usa la potencia actual."""

    df = pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-04-01 02:00:00",
            periods=4,
            freq="5min",
            tz="UTC"
        ),
        "park_kw": [1000, 1100, 1200, 1500]
    })

    resultado = crear_predicciones_persistencia(df)

    assert len(resultado) == 1
    assert resultado.iloc[0]["potencia_predicha_15min_kw"] == 1000
    assert resultado.iloc[0]["potencia_real_15min_kw"] == 1500


def test_potencias_inconsistentes():
    """Comprueba que se detectan potencias distintas en una misma fecha."""

    df = pd.DataFrame({
        "timestamp": [
            "2026-04-01 02:00:00",
            "2026-04-01 02:00:00"
        ],
        "park_kw": [1000, 2000]
    })

    with pytest.raises(ValueError):
        obtener_potencia_unica(df)
