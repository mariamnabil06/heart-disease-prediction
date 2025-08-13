# 1. استيراد المكتبات
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 2. تحميل البيانات النظيفة
df = pd.read_csv("cleaned_heart.csv")

# 3. فصل المدخلات عن المخرجات
X = df.drop('target', axis=1)

# 4. تطبيق PCA
pca = PCA()
X_pca = pca.fit_transform(X)

# 5. حساب نسبة التباين لكل مكون
explained_variance = pca.explained_variance_ratio_

# 6. رسم رسم بياني يوضح نسبة التباين
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o', linestyle='--')
plt.title('Explained Variance by Principal Components')
plt.xlabel('Number of Components')
plt.ylabel('Explained Variance Ratio')
plt.grid(True)
plt.show()

cumulative_variance = explained_variance.cumsum()
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o')
plt.axhline(y=0.90, color='r', linestyle='--', label='90% Threshold')
plt.title('Cumulative Explained Variance')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Variance Ratio')
plt.legend()
plt.grid(True)
plt.show()
