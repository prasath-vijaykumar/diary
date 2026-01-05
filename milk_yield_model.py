# ===============================
# Milk Yield Classification Model
# ===============================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras import models, layers

# -------------------------------
# 1. Load data
# -------------------------------
df_features = pd.read_csv("echotexture_features.csv")

print("Data shape:", df_features.shape)
print(df_features.head())

# -------------------------------
# 2. Select features & labels
# -------------------------------
features = [
    'Gradient_Mean_value',
    'Homogenity',
    'Contrast',
    'Correlation',
    'Energy',
    'Entropy',
    'Percentage_non-zero_Gradients',
    'St._Deviation'
]

X = df_features[features].values
y = df_features['Label'].values

# -------------------------------
# 3. Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# -------------------------------
# 4. Feature scaling
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# 5. Build neural network
# -------------------------------
model = models.Sequential([
    layers.Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dropout(0.3),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------------
# 6. Train model
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=16,
    validation_split=0.2
)

# -------------------------------
# 7. Evaluate model
# -------------------------------
pred = model.predict(X_test)
pred = (pred > 0.5).astype(int)

print("\nClassification Report:\n")
print(classification_report(y_test, pred))

print("Confusion Matrix:\n")
print(confusion_matrix(y_test, pred))

# -------------------------------
# 8. Plot accuracy
# -------------------------------
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()
