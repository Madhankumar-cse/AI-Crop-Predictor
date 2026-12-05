
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset
df = pd.read_csv("ML models/crop_yield_train_1600 (1).csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)
print(df.head())

# 2. Input Features
X = df.drop("crop_type", axis=1)

# 3. Target Output
y = df["crop_type"]

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 5. Create ML Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 6. Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 7. Test Model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 8. Save Trained Model
joblib.dump(model, "crop_model.pkl")

# Save feature names
joblib.dump(list(X.columns), "features.pkl")

print("\nModel Saved Successfully!")
print("File: crop_model.pkl")
