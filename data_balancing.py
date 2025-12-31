import pandas as pd
from imblear

df = pd.read_csv("data/heart_selected.csv")
y = pd.read_csv("data/heart_cleaned.csv")["target"]


def SMOTE(random_state):
    pass


smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(df, y)

# Save balanced dataset
balanced_df = pd.DataFrame(X_resampled, columns=df.columns)
balanced_df["target"] = y_resampled
balanced_df.to_csv("data/heart_balanced.csv", index=False)

print("Data Balancing Done!")
