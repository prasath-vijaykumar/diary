import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# --- Load Dataset ---
print("\n--- Loading file ---")
df = pd.read_csv("features_labels.csv")
print("Dataset shape:", df.shape)
print("\nColumns:", df.columns)

# --- Separate Features and Labels ---
X = df.drop("Label", axis=1)
y = df["Label"]

# --- Encode Labels ---
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print("\nEncoded classes:", label_encoder.classes_)

# --- Feature Scaling ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Train-Test Split ---
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --- Train Model ---
model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
model.fit(X_train, y_train)

# --- Predictions ---
y_pred = model.predict(X_test)

# --- Evaluation ---
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, labels=[0,1,2], target_names=label_encoder.classes_))

print("Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# --- Save Model and Encoder ---
joblib.dump(model, "milk_yield_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n✅ Model, Label Encoder, and Scaler saved successfully!")
