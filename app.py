import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("models/crop_model.pkl")

st.title("Crop Recommendation System")

st.write(
    "Enter the soil and climate measurements "
    "to get a suitable crop recommendation."
)

N = st.number_input("Nitrogen (N)", min_value=0.0)
P = st.number_input("Phosphorus (P)", min_value=0.0)
K = st.number_input("Potassium (K)", min_value=0.0)

temperature = st.number_input("Temperature")
humidity = st.number_input("Humidity")
ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0)
rainfall = st.number_input("Rainfall")

if st.button("Recommend Crop"):

    values = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=[
            "N", "P", "K", "temperature",
            "humidity", "ph", "rainfall"
        ]
    )

    prediction = model.predict(values)

    st.success("Recommended crop: " + prediction[0])
