
import joblib
import pandas as pd

# ۱. لود کردن مدل ذخیره شده

model = joblib.load(r'C:\Users\Emperatoor Co\Desktop\churn_model.pkl')

# ۲. ایجاد داده‌های یک مشتری جدید (نمونه فرضی)
# نکته: ستون‌ها باید دقیقاً مثل فایل نهایی (۳۱ ستون) باشند
new_customer = {
    'SeniorCitizen': 0,
    'tenure': 5, # مشتری تازه وارد (۵ ماه)
    'MonthlyCharges': 85.0,
    'TotalCharges': 425.0,
    'gender_Male': True,
    'Partner_Yes': False,
    'Dependents_Yes': False,
    'PhoneService_Yes': True,
    'MultipleLines_No phone service': False,
    'MultipleLines_Yes': True,
    'InternetService_Fiber optic': True, # اینترنت پرسرعت گران
    'InternetService_No': False,
    'OnlineSecurity_No internet service': False,
    'OnlineSecurity_Yes': False,
    'OnlineBackup_No internet service': False,
    'OnlineBackup_Yes': False,
    'DeviceProtection_No internet service': False,
    'DeviceProtection_Yes': True,
    'TechSupport_No internet service': False,
    'TechSupport_Yes': False,
    'StreamingTV_No internet service': False,
    'StreamingTV_Yes': True,
    'StreamingMovies_No internet service': False,
    'StreamingMovies_Yes': True,
    'Contract_One year': False,
    'Contract_Two year': False, # قرارداد ماهانه (پرخطر)
    'PaperlessBilling_Yes': True,
    'PaymentMethod_Credit card (automatic)': False,
    'PaymentMethod_Electronic check': True,
    'PaymentMethod_Mailed check': False
}

# تبدیل به DataFrame
df_new = pd.DataFrame([new_customer])

# ۳. انجام پیش‌بینی
prediction = model.predict(df_new)
probability = model.predict_proba(df_new)[:, 1]

print("--- Prediction for New Customer ---")
if prediction[0] == 1:
    print(f"Result: High Risk! This customer is likely to CHURN.")
else:
    print(f"Result: Low Risk. This customer is likely to STAY.")

print(f"Churn Probability: {probability[0]:.2f}")