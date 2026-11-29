
import pickle
import streamlit as st
from pathlib import Path

# Configuración de la página
st.set_page_config(
    page_title="Aruba Energy Predictor",
    page_icon="🌬️"
)

# Título de la aplicación
st.title("🌬️ Aruba Energy Predictor")

# Descripción
st.write("Sistema de predicción de generación de energía eólica.")

st.write("Horizonte de predicción: 15 minutos.")


# Comprobar el estado del modelo
st.subheader("Estado del modelo predictivo")


# Permitir utilizar el modelo provisional durante el desarrollo
modo_prueba = st.checkbox("Usar modelo provisional de prueba")

if modo_prueba:
    nombre_modelo = "modelo_prueba.pkl"
    st.info("Modo de prueba activado. El modelo siempre predice 1000 kW.")
else:
    nombre_modelo = "modelo_aruba_energia.pkl"

ruta_modelo = Path(__file__).resolve().parent / nombre_modelo


if not ruta_modelo.exists():
    st.warning("El archivo del modelo todavía no existe.")
elif ruta_modelo.stat().st_size == 0:
    st.warning("El modelo predictivo todavía no está entrenado.")

else:
    try:
        with open(ruta_modelo, "rb") as archivo:
            modelo = pickle.load(archivo)

        if hasattr(modelo, "predict"):
            st.success("Modelo predictivo cargado correctamente.")
        else:
            st.error("El archivo no contiene un modelo compatible.")

    except Exception:
        st.error("No se ha podido cargar el modelo predictivo.")


