# 1. Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 2. Load cleaned data
df = pd.read_csv("cleaned_heart.csv")
X = df.drop("target", axis=1)
y = df["target"].astype(int)

# 3. Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Define the best model (based on previous tuning)
best_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    min_samples_split=2,
    random_state=42
)

# 5. Train the model
best_model.fit(X_train, y_train)

# 6. Evaluate the model
y_pred = best_model.predict(X_test)
print("🔍 Model Evaluation:")
print("✅ Accuracy:", round(accuracy_score(y_test, y_pred), 2))
print("📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("🧾 Classification Report:")
print(classification_report(y_test, y_pred))

# 7. Save the trained model
joblib.dump(best_model, "final_model.pkl")
print("✅ Model saved successfully as 'final_model.pkl'")

