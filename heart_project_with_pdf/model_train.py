import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle, os
import matplotlib.pyplot as plt

# -----------------------------
# Load dataset
# -----------------------------
CSV_PATH = "data.csv"
df = pd.read_csv(CSV_PATH)

# ✅ USE CORRECT COLUMN NAME
features = ["age","gender","trestbps","chol","oldpeak","thal"]

X = df[features]
y = df["target"]

print("Feature columns:", X.columns.tolist())
print("Class distribution:\n", y.value_counts())

# -----------------------------
# Train test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Random Forest (NO SCALER)
# -----------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    class_weight="balanced",   # ⭐ VERY IMPORTANT
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", acc)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# Save model (NO scaler)
# -----------------------------
with open("model.pkl","wb") as f:
    pickle.dump(model, f)

# -----------------------------
# Feature importance plot
# -----------------------------
fi = model.feature_importances_
plt.figure(figsize=(6,3))
plt.barh(features, fi)
plt.xlabel("Importance")
plt.title("Heart Disease Feature Importance")
plt.tight_layout()

os.makedirs("static/images", exist_ok=True)
plt.savefig("static/images/feature_importance.png", dpi=150)
plt.close()

print("\n✅ Saved model.pkl")
print("✅ Feature importance saved at static/images/feature_importance.png")
