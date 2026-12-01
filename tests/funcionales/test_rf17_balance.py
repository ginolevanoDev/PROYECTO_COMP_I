
from src.app.balance import calcular_deficit


def test_deficit_positivo():
    """Comprueba que se calcula correctamente el déficit."""

    resultado = calcular_deficit(150000, 1000)

    assert resultado == 149000


def test_deficit_cero():
    """Comprueba el caso en que demanda y generación coinciden."""

    resultado = calcular_deficit(1000, 1000)

    assert resultado == 0


def test_excedente_eolico():
    """Comprueba que se obtiene un valor negativo si sobra generación."""

    resultado = calcular_deficit(1000, 1500)

    assert resultado == -500


def test_valores_decimales():
    """Comprueba que funciona también con números decimales."""

    resultado = calcular_deficit(1500.50, 1000.25)

    assert resultado == 500.25
