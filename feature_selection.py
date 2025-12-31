import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

# Load dataset
df = pd.read_csv("data/heart_cleaned.csv")

# Separate features and target
X = df.drop(columns=["target"])  # Features
y = df["target"]  # Target

# Select all 13 features
selector = SelectKBest(score_func=f_classif, k=13)  # Changed k=10 to k=13
X_new = selector.fit_transform(X, y)

# Get selected feature names
selected_features = X.columns[selector.get_support()]
print("Selected Features:", selected_features)

# Save selected features
X[selected_features].to_csv("data/heart_selected.csv", index=False)

print("Feature Selection Done! ✅ All 13 Features Selected")
