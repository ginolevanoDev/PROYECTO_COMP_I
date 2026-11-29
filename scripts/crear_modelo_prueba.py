
import pickle
from pathlib import Path
from sklearn.dummy import DummyRegressor

# Crear un modelo sencillo para realizar pruebas
modelo = DummyRegressor(strategy="constant", constant=1000.0)

# Entrenar el modelo con datos de ejemplo
modelo.fit([[1], [2], [3]], [1000, 1000, 1000])

# Guardar el modelo provisional
ruta = Path(__file__).resolve().parents[1] / "modelo_prueba.pkl"

with open(ruta, "wb") as archivo:
    pickle.dump(modelo, archivo)

print("Modelo provisional creado correctamente.")
