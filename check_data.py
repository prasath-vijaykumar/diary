import pandas as pd

print("\n--- Loading files ---")

df_labels = pd.read_csv("milk_yield_labels.csv")
df_features = pd.read_csv("echotexture_features.csv")

print("\nLabels file shape:", df_labels.shape)
print("Features file shape:", df_features.shape)

print("\n--- LABEL COLUMNS ---")
print(df_labels.columns)

print("\n--- FEATURE COLUMNS ---")
print(df_features.columns)

print("\n--- SAMPLE LABEL DATA ---")
print(df_labels.head())

print("\n--- SAMPLE FEATURE DATA ---")
print(df_features.head())
