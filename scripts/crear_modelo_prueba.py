
import pickle
from pathlib import Path
from sklearn.dummy import DummyRegressor

# Crear un modelo sencillo para realizar pruebas
modelo = DummyRegressor(strategy="constant", constant=1000.0)

# Entrenar el modelo con tres variables de ejemplo
modelo.fit(
    [
        [20.0, 28.0, 70.0],
        [30.0, 30.0, 65.0],
        [40.0, 32.0, 55.0]
    ],
    [1000, 1000, 1000]
)

# Guardar el modelo provisional
ruta = Path(__file__).resolve().parents[1] / "modelo_prueba.pkl"

with open(ruta, "wb") as archivo:
    pickle.dump(modelo, archivo)

print("Modelo provisional creado correctamente.")
