# 1. استيراد المكتبات
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# 2. تحميل البيانات
df = pd.read_csv("cleaned_heart.csv")
X = df.drop("target", axis=1)
y = df["target"]
y = y.astype(int)


# ----------------------------
# ✅ الطريقة 1: Chi-Square Test
print("\n--- Chi-Square Feature Selection ---")
chi_selector = SelectKBest(score_func=chi2, k='all')

# لازم البيانات تكون موجبة فقط
X_chi = X.copy()
min_val = X_chi.min().min()
if min_val < 0:
    X_chi += abs(min_val) + 1

chi_selector.fit(X_chi, y)
chi_scores = chi_selector.scores_

# عرض النتائج
chi_results = pd.DataFrame({
    "Feature": X.columns,
    "Chi2 Score": chi_scores
}).sort_values(by="Chi2 Score", ascending=False)

print(chi_results)

# ----------------------------
# ✅ الطريقة 2: RFE (Recursive Feature Elimination)
print("\n--- RFE (Recursive Feature Elimination) ---")
model = LogisticRegression(max_iter=1000)
rfe = RFE(model, n_features_to_select=10)
rfe.fit(X, y)

rfe_results = pd.DataFrame({
    "Feature": X.columns,
    "Selected": rfe.support_,
    "Ranking": rfe.ranking_
})

print(rfe_results[rfe_results["Selected"] == True])

# ----------------------------
# ✅ الطريقة 3: Feature Importance من Random Forest
print("\n--- Feature Importance (Random Forest) ---")
forest = RandomForestClassifier(random_state=42)
forest.fit(X, y)

importances = forest.feature_importances_
forest_results = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print(forest_results)
