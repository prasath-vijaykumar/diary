import pandas as pd

df_features = pd.read_csv("echotexture_features.csv")
df_labels = pd.read_csv("milk_yield_labels.csv")

print("FEATURE COLUMNS:")
for col in df_features.columns:
    print(col)

print("\nLABEL COLUMNS:")
print(df_labels.columns)
