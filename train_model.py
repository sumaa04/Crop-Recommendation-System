import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("Crop_recommendation.csv")

print("Dataset Loaded Successfully")
print(data.head())


# -----------------------------
# Split Features and Label
# -----------------------------
X = data.drop("label", axis=1)
y = data["label"]


# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# Train Model
# -----------------------------
model = RandomForestClassifier()

model.fit(X_train, y_train)

print("Model Training Completed")


# -----------------------------
# Test Model
# -----------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)


# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "crop_model.pkl")

print("Model saved as crop_model.pkl")