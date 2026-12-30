
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "models" / "final_house_price_model.joblib"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write(
    "Enter district housing information to estimate "
    "its median house value."
)

st.info(
    "This model predicts district-level median house value, "
    "not an individual property's selling price."
)

# Input fields
st.subheader("Housing Information")

med_inc = st.number_input(
    "Median Income (tens of thousands of dollars)",
    min_value=0.0,
    max_value=20.0,
    value=5.0
)

house_age = st.number_input(
    "Median House Age",
    min_value=1.0,
    max_value=52.0,
    value=25.0
)

ave_rooms = st.number_input(
    "Average Rooms",
    min_value=0.0,
    value=5.0
)

ave_bedrms = st.number_input(
    "Average Bedrooms",
    min_value=0.0,
    value=1.0
)

population = st.number_input(
    "Population",
    min_value=1.0,
    value=1000.0
)

ave_occup = st.number_input(
    "Average Occupancy",
    min_value=0.0,
    value=3.0
)

latitude = st.number_input(
    "Latitude",
    min_value=32.0,
    max_value=42.0,
    value=34.05
)

longitude = st.number_input(
    "Longitude",
    min_value=-124.0,
    max_value=-114.0,
    value=-118.25
)

# Prediction
if st.button("Predict House Value", type="primary"):

    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.metric(
        "Predicted Median House Value",
        f"${prediction * 100000:,.2f}"
    )

    st.caption(
        "This is an estimate based on the trained "
        "California Housing dataset."
    )
