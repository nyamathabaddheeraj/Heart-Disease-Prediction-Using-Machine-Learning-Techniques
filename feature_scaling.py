import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/heart_balanced.csv")

X = df.drop(columns=["target"])
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaled data
scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
scaled_df["target"] = y
scaled_df.to_csv("data/heart_scaled.csv", index=False)

print("Feature Scaling Done!")
