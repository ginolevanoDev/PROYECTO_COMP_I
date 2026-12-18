
def calcular_deficit(demanda_kw, potencia_kw):
    """
    Calcula la diferencia entre la demanda esperada
    y la potencia eólica prevista.

    Un resultado positivo indica déficit.
    Un resultado negativo indica excedente eólico.
    """
    return demanda_kw - potencia_kw
