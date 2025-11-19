from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
import os

# Define parameters
sequence_length = 30
selected_columns = [
    'Rainfall (mm)', 'Inflow (cusecs)', 'Outflow (cusecs)', 'Level (ft)', 'Storage (mcft)', 'Storage Level (%)',
    'Seepage Detection (mm/day)', 'Dam Deformation (mm)', 'Crack Monitoring (frequency/day)', 'Water Quality - pH',
    'Water Quality - Turbidity (NTU)', 'Water Quality - Dissolved Oxygen (mg/L)',
    'Aquatic Ecosystem Health - Algae Blooms (count)', 'Water Quality - Contamination Level (%)'
]
threshold_level = 100  # Adjust this based on actual safety levels

# Ensure paths are system-agnostic
base_dir = os.getcwd()
model_path = os.path.join(base_dir, "dam_model_prediction.h5")
scaler_path = os.path.join(base_dir, "scalar.pkl")
data_path = os.path.join(base_dir, "chembarambakkam_with_parameters.csv")

# Load model and scaler
try:
    model = tf.keras.models.load_model(model_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
except (FileNotFoundError, OSError) as e:
    print(f"Error loading files: {e}")
    exit()

# Load dataset for historical data
try:
    data = pd.read_csv(data_path, parse_dates=['Date'], index_col='Date')
except FileNotFoundError:
    print(f"Dataset file not found at {data_path}. Please check the path.")
    exit()

app = Flask(__name__)

# Store the latest alert to be accessed by the citizen interface
latest_alert = {"alert": "green", "message": "Safe water levels"}

def predict_water_level(date):
    """Predicts dam parameters for a given date."""
    date = pd.to_datetime(date)
    recent_data = data[data.index <= date].tail(sequence_length)

    if len(recent_data) < sequence_length:
        return {"error": "Not enough historical data to make a prediction"}

    recent_values = recent_data[selected_columns].values
    recent_values_scaled = scaler.transform(recent_values)
    input_sequence = np.array([recent_values_scaled])

    prediction = model.predict(input_sequence)[0]
    prediction_rescaled = scaler.inverse_transform(np.array([prediction]))[0]

    return {col: round(pred, 2) for col, pred in zip(selected_columns, prediction_rescaled)}

@app.route("/predict", methods=["POST"])
def predict():
    global latest_alert

    data = request.json
    date = data.get("date")

    if not date:
        return jsonify({"error": "Missing date"}), 400

    prediction = predict_water_level(date)

    if "error" in prediction:
        return jsonify(prediction), 400

    water_level = prediction["Level (ft)"]
    alert = "green"
    message = "Safe water levels"

    if water_level > threshold_level:
        alert = "red"
        message = "Evacuation needed!"
    elif water_level > threshold_level * 0.8:
        alert = "yellow"
        message = "Water level is rising. Stay alert."

    latest_alert = {"alert": alert, "message": message}

    return jsonify({"prediction": prediction, "alert": alert, "message": message})

@app.route("/get_alert", methods=["GET"])
def get_alert():
    """Fetches the latest alert for the citizen page."""
    return jsonify(latest_alert)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")

