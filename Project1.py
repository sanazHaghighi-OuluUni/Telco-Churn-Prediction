import pandas as pd
import numpy as np

# ۱. بارگذاری داده (Data Ingestion) [cite: 425]
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)

# ۲. بررسی اسکیما و تایپ ستون‌ها [cite: 428, 429]
print("--- Data Info ---")
print(df.info())

# ۳. بررسی کیفیت اولیه (تعداد ردیف‌های تکراری و مقادیر خالی) [cite: 429]
print("\n--- Missing Values ---")
print(df.isnull().sum())
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# ۱. تبدیل TotalCharges به عددی و پیدا کردن ناداشته‌های مخفی
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# ۲. حالا دوباره چک کنیم چندتا ناداشته واقعی داریم
print("Actual Missing Values after conversion:")
print(df.isnull().sum())

# ۳. بررسی نسبت کلاس‌ها برای تشخیص Bias و Imbalance (بند ۳.۳ و ۳.۴ نقشه راه)
print("\n--- Churn Distribution ---")
print(df['Churn'].value_counts(normalize=True)) # نسبت کلاس‌ها را به درصد نشان می‌دهد

# --- گام ۳: پاک‌سازی (Cleaning) --- 

# ۱. حذف ردیف‌های دارای مقدار گم‌شده (آن ۱۱ مورد) 
df.dropna(inplace=True)

# ۲. حذف ستون customerID (چون ویژگی پیش‌بینی‌کننده نیست و فقط شناسه‌ است)
df.drop('customerID', axis=1, inplace=True)

# ۳. تبدیل متغیر هدف (Churn) به اعداد ۰ و ۱ برای محاسبات بعدی (Encoding) 
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print("Cleaning Completed!")
print(f"New Data Shape: {df.shape}")
print(df.head())

import matplotlib.pyplot as plt
import seaborn as sns

# ۱. تنظیم استایل نمودارها
sns.set(style="whitegrid")

# ۲. تحلیل توزیع ویژگی‌های عددی (بند ۴.۱ نقشه راه)
# بررسی اینکه آیا هزینه‌ها یا سابقه حضور مشتری توزیع نرمال دارند یا خیر
df[['tenure', 'MonthlyCharges', 'TotalCharges']].hist(bins=30, figsize=(15, 10))
plt.suptitle("Distribution of Numerical Features")
plt.show()

# ۳. تحلیل رابطه نوع قرارداد و ریزش (بند ۴.۵ نقشه راه)
# شناسایی سگمنت‌های پرخطر
plt.figure(figsize=(10, 6))
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title('Churn Rate by Contract Type')
plt.show()

# ۴. ماتریس همبستگی برای شناسایی Leakage و روابط قوی (بند ۴.۲ و ۴.۴ نقشه راه)
plt.figure(figsize=(12, 8))
corr_matrix = df.select_dtypes(include=['number']).corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# # تبدیل متغیرهای متنی به عددی (بند ۳.۵ و ۵.۶ نقشه راه)
# df_final = pd.get_dummies(df, drop_first=True)

# print("Feature Engineering (Encoding) Completed!")
# print(f"Final features count: {df_final.shape[1]}")
# print(df_final.head())

# تبدیل متغیرهای متنی به عددی (بند ۵ نقشه راه)
# این کار تعداد ستون‌ها را افزایش می‌دهد چون هر دسته تبدیل به یک ستون جدید می‌شود
df_final = pd.get_dummies(df, drop_first=True)

print("\n--- Feature Engineering Results ---")
print(f"Original columns: {df.shape[1]}")
print(f"New columns after Encoding: {df_final.shape[1]}") # باید حدود ۳۰ ستون شود
print("\nFirst 5 rows of processed data:")
print(df_final.head())

from sklearn.model_selection import train_test_split

# ۱. جدا کردن ویژگی‌ها (X) از هدف (y) [cite: 624, 625]
X = df_final.drop('Churn', axis=1)
y = df_final['Churn']

# ۲. تقسیم داده‌ها با نسبت 80 به 20 [cite: 626]
# استفاده از stratify برای حفظ توازن کلاس‌ها [cite: 627]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n--- Step 7: Data Split Completed ---")
print(f"Total samples: {len(df_final)}")
print(f"Training set: {len(X_train)} (80%)")
print(f"Testing set: {len(X_test)} (20%)")


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# گام ۷: تقسیم داده‌ها (Train/Test Split) طبق بند 565 نقشه راه
# جدا کردن ویژگی‌ها (X) از هدف (y)
X = df_final.drop('Churn', axis=1)
y = df_final['Churn']

# تقسیم به 80% آموزش و 20% تست با رعایت توازن کلاس‌ها (Stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n--- Step 7: Data Split Completed ---")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# گام ۸: آموزش مدل (Modeling) طبق بند 566 نقشه راه
# استفاده از RandomForest با تنظیم وزن کلاس‌ها برای حل ناترازی
model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# گام ۱۰: ارزیابی نهایی (Evaluation) طبق بند 568 نقشه راه
y_pred = model.predict(X_test)

print("\n--- Step 10: Final Evaluation Report ---")
print(classification_report(y_test, y_pred))

# نمایش اهمیت ویژگی‌ها (Feature Importance) طبق بند 511
importances = pd.Series(model.feature_importances_, index=X.columns)
plt.figure(figsize=(10, 8))
importances.sort_values(ascending=False).head(10).plot(kind='barh')
plt.title('Top 10 Important Features for Product Strategy')
plt.show()

from sklearn.model_selection import GridSearchCV

# تنظیم پارامترها طبق بند 501 برای رسیدن به بهترین KPI
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(RandomForestClassifier(class_weight="balanced"), param_grid, cv=5, scoring='f1')
grid_search.fit(X_train, y_train)
print(f"Best Parameters: {grid_search.best_params_}") [cite: 504]

import joblib

# ذخیره مدل برای استفاده در API طبق بند 518
joblib.dump(model, 'churn_model.pkl')
print("Model saved as churn_model.pkl") [cite: 522]
