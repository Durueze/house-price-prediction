from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="California House Price Predictor", page_icon="🏡", layout="wide")
st.title("🏡 California House Price Predictor")
st.write("Estimate a property's median value using the California Housing machine-learning model.")
st.info("Educational estimate only. This model was trained on historical California census-area data; it is not a professional property valuation.")

if not MODEL_PATH.exists():
    st.error("The trained model is missing. Run `python train_model.py` locally, then commit the generated `models/` folder to GitHub.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
model = load_model()

metrics = {}
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text())

with st.sidebar:
    st.header("Property information")
    st.caption("Enter the census-area characteristics below.")
    med_inc = st.number_input("Median income (in $10,000s)", min_value=0.5, max_value=20.0, value=3.5, step=0.1)
    house_age = st.number_input("Median house age (years)", min_value=1.0, max_value=52.0, value=25.0, step=1.0)
    ave_rooms = st.number_input("Average rooms", min_value=1.0, max_value=20.0, value=5.0, step=0.1)
    ave_bedrms = st.number_input("Average bedrooms", min_value=0.2, max_value=5.0, value=1.0, step=0.1)
    population = st.number_input("Population", min_value=1.0, max_value=40000.0, value=1000.0, step=100.0)
    ave_occup = st.number_input("Average household occupancy", min_value=0.5, max_value=20.0, value=3.0, step=0.1)
    latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=34.05, step=0.01, format="%.2f")
    longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-118.24, step=0.01, format="%.2f")
    predict = st.button("Predict house price", type="primary", use_container_width=True)

if predict:
    row = pd.DataFrame([{
        "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms, "Population": population,
        "AveOccup": ave_occup, "Latitude": latitude, "Longitude": longitude,
    }])
    prediction = float(model.predict(row)[0]) * 100000
    st.subheader("Estimated median house value")
    st.metric("Predicted value", f"${prediction:,.0f}")
    st.caption("The dataset target is expressed in units of $100,000; the app converts it to USD.")

if metrics:
    st.divider()
    st.subheader("Model evaluation")
    st.write(f"Selected model: **{metrics.get('best_model', 'Not available')}**")
    selected = metrics.get("results", {}).get(metrics.get("best_model", ""), {})
    c1, c2 = st.columns(2)
    if "MAE" in selected:
        c1.metric("Test MAE", f"${selected['MAE'] * 100000:,.0f}")
    if "R2" in selected:
        c2.metric("Test R²", f"{selected['R2']:.3f}")
    st.caption("MAE is the average absolute prediction error. R² describes how much variation in the test prices is explained by the model.")
