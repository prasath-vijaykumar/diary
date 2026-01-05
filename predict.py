import pandas as pd
import numpy as np
from joblib import load

# Load model and scaler
model = load("milk_yield_model.pkl")
scaler = load("scaler.pkl")
label_encoder = load("label_encoder.pkl")

# Input features
input_features = pd.DataFrame(
    [[0.90, 0.80, 2.60, 0.85, 2.5, 0.25, 52, 0.28]],
    columns=['Gradient_Mean_value', 'Homogenity', 'Contrast', 'Correlation',
             'Energy', 'Entropy', 'Percentage_non-zero_Gradients', 'St._Deviation']
)

# Scale and predict
scaled_features = scaler.transform(input_features)
prediction = model.predict(scaled_features)
predicted_label = label_encoder.inverse_transform(prediction)

print("Predicted Milk Yield Stage:", predicted_label[0])
