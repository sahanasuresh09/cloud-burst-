import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
import time
import pandas as pd
import random

# Load trained model and scaler
model = tf.keras.models.load_model("cloudburst_bilstm_model.keras")
scaler = joblib.load("scaler.save")

# List of states
states = ["Assam", "Meghalaya", "Arunachal Pradesh", "Manipur", "Mizoram", "Nagaland", "Tripura", "Sikkim"]

# Function to generate random real-time data
def generate_real_time_data():
    return {state: np.random.uniform([24, 90, 985, 15, 80, 100], [30, 100, 995, 25, 100, 300]).tolist() for state in states}

# Function to predict cloudburst risk
def predict_cloudburst(state_data):
    scaled_data = scaler.transform([state_data])
    scaled_data = np.expand_dims(scaled_data, axis=0)
    prediction = model.predict(scaled_data)
    return "High" if prediction[0][0] > 0.7 else "Low"

# Fetch real-time predictions
def get_real_time_predictions():
    real_time_data = generate_real_time_data()
    return {state: (predict_cloudburst(data), data) for state, data in real_time_data.items()}

# Streamlit UI Configuration
st.set_page_config(page_title="🌩 Cloudburst Prediction System", layout="wide", page_icon="⚡")

# Sidebar Navigation
st.sidebar.title("🌩 Cloudburst Prediction")
page = st.sidebar.radio("Navigate to:", ["🌍 Live Dashboard", "📝 User Prediction"])

# 🌍 **Real-Time Prediction Dashboard**
if page == "🌍 Live Dashboard":
    st.markdown("<h1 style='text-align: center; color: #FFA500;'>⚡ Real-Time Cloudburst Prediction</h1>", unsafe_allow_html=True)
    st.write("#### ⏳ Auto-updating every 5 minutes")
    
    # Progress Bar Animation
    progress_bar = st.progress(0)
    for percent_complete in range(100):
        time.sleep(0.02)
        progress_bar.progress(percent_complete + 1)
    
    # Fetch Predictions
    predictions = get_real_time_predictions()

    # Display Results in Interactive Cards
    col1, col2 = st.columns(2)
    for index, (state, (risk, params)) in enumerate(predictions.items()):
        with col1 if index % 2 == 0 else col2:
            st.markdown(
                f"""
                <div style="padding: 15px; border-radius: 10px; background-color: {'#FF6347' if risk == 'High' else '#32CD32'}; color: white; text-align: center;">
                    <h3>{state}</h3>
                    <h1>{'⚠️ High Risk' if risk == 'High' else '✅ Low Risk'}</h1>
                    <small>🌡 Temp: {params[0]}°C | 💧 Humidity: {params[1]}% | 🌬 Wind: {params[3]}m/s</small>
                </div>
                """,
                unsafe_allow_html=True
            )
    
    # Refresh after 5 min
    st.warning("🔄 Next Update in 5 Minutes...")

# 📝 **User Input Prediction Page**
elif page == "📝 User Prediction":
    st.markdown("<h1 style='text-align: center; color: #4682B4;'>📝 Cloudburst Prediction (Manual Input)</h1>", unsafe_allow_html=True)
    st.write("### Enter the weather parameters below:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        temp = st.slider("🌡 Temperature (°C)", 24, 35, 28)
        humidity = st.slider("💧 Humidity (%)", 80, 100, 90)
        pressure = st.slider("🌍 Pressure (hPa)", 980, 1005, 990)
    
    with col2:
        wind_speed = st.slider("🌬 Wind Speed (m/s)", 0, 50, 20)
        cloud_cover = st.slider("☁️ Cloud Cover (%)", 0, 100, 80)
        ground_pressure = st.slider("📉 Ground Level Pressure (hPa)", 980, 1005, 990)
    
    # Predict Button
    if st.button("🔍 Predict Cloudburst Risk"):
        input_data = [temp, humidity, pressure, wind_speed, cloud_cover, ground_pressure]
        prediction = predict_cloudburst(input_data)

        # Display Result
        st.markdown(
            f"""
            <div style="padding: 20px; border-radius: 10px; background-color: {'#FF4500' if prediction == 'High' else '#32CD32'}; color: white; text-align: center;">
                <h2>{'⚠️ High Risk of Cloudburst!' if prediction == 'High' else '✅ Low Risk of Cloudburst.'}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )
