import pandas as pd

# Load dataset
df = pd.read_csv("data/heart.csv")

# Check for missing values
print("Missing values:\n", df.isnull().sum())

# Check for duplicates
print("Duplicate rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Remove null values (if any)
df = df.dropna()

# Save cleaned data
df.to_csv("data/heart_cleaned.csv", index=False)

print("Data Preprocessing Done! Cleaned dataset saved.")
