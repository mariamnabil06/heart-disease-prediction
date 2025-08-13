# 1. استيراد المكتبات
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. تحميل البيانات
df = pd.read_csv("cleaned_heart.csv")
X = df.drop("target", axis=1)
y = df["target"].astype(int)

# 3. تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. تحديد النموذج اللي عاوزين نعمله Tuning (مثلاً Random Forest)
model = RandomForestClassifier(random_state=42)

# 5. تحديد مجموعة الإعدادات اللي نجربها
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}

# 6. استخدام GridSearchCV لتجربة كل التركيبات
grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

# 7. طباعة أفضل إعداد وأفضل دقة
print("Best Parameters:", grid_search.best_params_)

# 8. تجربة النموذج النهائي على بيانات الاختبار
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("Accuracy on Test Set:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))
