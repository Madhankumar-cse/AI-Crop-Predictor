import joblib
import pandas as pd

model = joblib.load("crop_model.pkl")

data = {
    "cultivated_area_acres": [5],
    "rainfall_mm": [800],
    "temperature_c": [30],
    "soil_ph": [6.5],
    "nitrogen_kg_acre": [50],
    "phosphorus_kg_acre": [30],
    "potassium_kg_acre": [40],
    "organic_matter_percent": [2.5],
    "irrigation_coverage_percent": [70],
    "pest_pressure_index": [0.2]
}

input_data = pd.DataFrame(data)

prediction = model.predict(input_data)

print("Predicted Crop:", prediction[0])