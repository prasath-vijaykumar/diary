import pandas as pd
import numpy as np

# Number of samples per class
samples_per_class = 15

# Seed for reproducibility
np.random.seed(42)

# Function to generate features for each class
def generate_features(mean_vals):
    return {
        "Gradient_Mean_value": np.round(np.random.normal(mean_vals[0], 0.05, samples_per_class), 2),
        "Homogenity": np.round(np.random.normal(mean_vals[1], 0.03, samples_per_class), 2),
        "Contrast": np.round(np.random.normal(mean_vals[2], 0.1, samples_per_class), 2),
        "Correlation": np.round(np.random.normal(mean_vals[3], 0.05, samples_per_class), 2),
        "Energy": np.round(np.random.normal(mean_vals[4], 0.05, samples_per_class), 2),
        "Entropy": np.round(np.random.normal(mean_vals[5], 0.02, samples_per_class), 2),
        "Percentage_non-zero_Gradients": np.random.randint(mean_vals[6]-5, mean_vals[6]+5, samples_per_class),
        "St._Deviation": np.round(np.random.normal(mean_vals[7], 0.02, samples_per_class), 2)
    }

# Mean values for each class: Low, Medium, High
low_means = [0.48, 0.61, 1.3, 0.56, 0.36, 0.13, 36, 0.13]
medium_means = [0.68, 0.7, 2.0, 0.68, 0.55, 0.2, 45, 0.2]
high_means = [0.88, 0.8, 2.6, 0.82, 0.72, 0.27, 52, 0.27]

# Generate features
low_features = generate_features(low_means)
medium_features = generate_features(medium_means)
high_features = generate_features(high_means)

# Create DataFrames
df_low = pd.DataFrame(low_features)
df_low["Label"] = "Low"

df_medium = pd.DataFrame(medium_features)
df_medium["Label"] = "Medium"

df_high = pd.DataFrame(high_features)
df_high["Label"] = "High"

# Combine all classes
df = pd.concat([df_low, df_medium, df_high], ignore_index=True)

# Shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save CSV
df.to_csv("features_labels.csv", index=False)
print("✅ Dataset 'features_labels.csv' created with shape:", df.shape)
