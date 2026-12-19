"""HU-39 (RF-12, RD-02): exportación y carga de modelos (contrato 5 de EP-07).

Seguridad (RNF-12): un .pkl puede ejecutar código al abrirse. Cargar solo los
generados por este repositorio; la app no debe aceptar .pkl subidos.
"""
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np

from src.utils.logger import get_logger

log = get_logger(__name__)

PAQUETES = {"sklearn": "scikit-learn", "numpy": "numpy", "pandas": "pandas", "torch": "torch"}
CLAVES = ("modelo", "features", "target", "versiones", "fecha_entrenamiento")


def _versiones():
    versiones = {"python": platform.python_version()}
    for clave, paquete in PAQUETES.items():
        try:
            versiones[clave] = metadata.version(paquete)
        except metadata.PackageNotFoundError:
            pass
    return versiones


def guardar_modelo(modelo, ruta, features, target="y_t15", extra=None):
    """Guarda {modelo, features, target, versiones, fecha_entrenamiento, extra} con joblib.

    `modelo` es un Pipeline u objeto con .predict(X), con el preprocesamiento dentro.
    """
    if not hasattr(modelo, "predict"):
        raise TypeError("El modelo debe tener un método predict.")
    features = list(features)
    if not features or len(set(features)) != len(features):
        raise ValueError("features no puede estar vacía ni tener repetidas.")
    paquete = {"modelo": modelo, "features": features, "target": target, "versiones": _versiones(),
               "fecha_entrenamiento": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "extra": dict(extra or {})}
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, ruta)
    log.info("Modelo guardado en %s (%d bytes)", ruta, ruta.stat().st_size)
    return ruta


def cargar_modelo(ruta):
    """Devuelve el dict guardado. Avisa si las versiones instaladas no coinciden."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe el modelo: {ruta}")
    if ruta.stat().st_size == 0:
        raise ValueError(f"El fichero {ruta.name} está vacío: el modelo aún no se ha exportado.")
    paquete = joblib.load(ruta)
    if not isinstance(paquete, dict) or any(c not in paquete for c in CLAVES):
        raise ValueError(f"{ruta.name} no se guardó con guardar_modelo().")
    actuales = _versiones()
    for lib, version in paquete["versiones"].items():
        if actuales.get(lib) != version:
            log.warning("%s: guardado con %s, instalado %s", lib, version, actuales.get(lib, "ninguna"))
    return paquete


def predecir(ruta_o_dict, df):
    """Selecciona las features en el orden guardado y devuelve las predicciones."""
    paquete = ruta_o_dict if isinstance(ruta_o_dict, dict) else cargar_modelo(ruta_o_dict)
    faltan = [c for c in paquete["features"] if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan variables de entrada: {', '.join(faltan)}")
    return np.asarray(paquete["modelo"].predict(df[paquete["features"]])).ravel()
