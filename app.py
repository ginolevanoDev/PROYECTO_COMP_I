
import pickle
import streamlit as st
from pathlib import Path
from src.app.balance import calcular_deficit


def formatear_kw(valor):
    """Da formato español a una potencia en kW."""
    numero = f"{valor:,.2f}"
    numero = numero.replace(",", "_")
    numero = numero.replace(".", ",")
    numero = numero.replace("_", ".")
    return f"{numero} kW"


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
modelo = None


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


# Formulario de entrada manual (HU-41)
st.subheader("Introducir datos meteorológicos")


with st.form("formulario_manual"):

    velocidad_viento = st.number_input(
        "Velocidad del viento (km/h)",
        min_value=0.0,
        max_value=150.0,
        value=20.0,
        help="Introduce la velocidad del viento en kilómetros por hora."
    )

    temperatura = st.number_input(
        "Temperatura (°C)",
        min_value=15.0,
        max_value=45.0,
        value=28.0,
        help="Introduce la temperatura en grados Celsius."
    )

    humedad = st.number_input(
        "Humedad relativa (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0,
        help="Introduce la humedad relativa del aire."
    )


    # Demanda esperada provisional (HU-42)
    demanda_esperada = st.number_input(
        "Demanda esperada (kW)",
        min_value=0.0,
        max_value=500000.0,
        value=121000.0,
        step=1000.0,
        help="Valor provisional para probar la visualización del déficit."
    )


    boton_predecir = st.form_submit_button("Predecir")



if boton_predecir:
    if modelo is None or not hasattr(modelo, "predict"):
        st.warning("No hay ningún modelo disponible para realizar la predicción.")

    elif modo_prueba:
        prediccion = modelo.predict([[velocidad_viento, temperatura, humedad]])[0]

        # Calculamos el déficit energético.
        deficit = calcular_deficit(demanda_esperada, prediccion)

        # Mostramos los resultados de la HU-42.
        st.subheader("Balance energético previsto a 15 minutos")
        st.info("Resultados provisionales de prueba, no predicciones reales.")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Potencia prevista", formatear_kw(prediccion))

        with col2:
            st.metric("Demanda esperada", formatear_kw(demanda_esperada))

        with col3:
            st.metric("Demanda no cubierta por eólica", formatear_kw(deficit))

    else:
        st.info("La predicción real se conectará cuando esté definido el modelo definitivo.")



