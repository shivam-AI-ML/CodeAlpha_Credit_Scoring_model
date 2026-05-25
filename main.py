

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)



print("\nLoading Dataset...\n")

df = pd.read_csv("data/credit_data.csv")

print(df.head())



print("\nDataset Info:\n")
print(df.info())

print("\nMissing Values:\n")
print(df.isnull().sum())



print("\nCreating New Features...\n")

# Debt-to-Income Ratio
df['DTI_Ratio'] = df['Debt'] / df['Income']

# Credit Utilization
df['Credit_Utilization'] = (
    df['UsedCredit'] / df['CreditLimit']
)

print(df.head())



# FEATURE ENGINEERING

df["DTI_Ratio"] = df["Debt"] / df["Income"]

df["Credit_Utilization"] = (
    df["UsedCredit"] / df["CreditLimit"]
)

# FEATURES

# FEATURE ENGINEERING

df["DTI_Ratio"] = df["Debt"] / df["Income"]

df["Credit_Utilization"] = (
    df["UsedCredit"] / df["CreditLimit"]
)

# FEATURES

df["DTI_Ratio"] = df["Debt"] / df["Income"]

df["Credit_Utilization"] = (
    df["UsedCredit"] / df["CreditLimit"]
)

# FEATURES

X = df[
    [
        "Income",
        "Debt",
        "LatePayments",
        "Age",
        "UsedCredit",
        "CreditLimit",
        "DTI_Ratio",
        "Credit_Utilization"
    ]
]
print(X.columns.tolist())

y = df["Default"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


print("\nTraining Logistic Regression...\n")

lr_model = LogisticRegression()

lr_model.fit(X_train, y_train)



y_pred = lr_model.predict(X_test)

y_prob = lr_model.predict_proba(X_test)[:,1]


print("\nMODEL EVALUATION\n")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("Precision:",
      precision_score(y_test, y_pred))

print("Recall:",
      recall_score(y_test, y_pred))

print("F1 Score:",
      f1_score(y_test, y_pred))

print("ROC-AUC:",
      roc_auc_score(y_test, y_prob))

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")

print(confusion_matrix(y_test, y_pred))


print("\nTraining Random Forest...\n")

rf_model = RandomForestClassifier()

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Accuracy:",
      accuracy_score(y_test, rf_pred))



joblib.dump(rf_model, "model/credit_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\nModel Saved Successfully!")



print("\nNEW CUSTOMER PREDICTION\n")



new_customer = pd.DataFrame([[
    30000,
    25000,
    6,
    45,
    9000,
    10000,
    25000 / 30000,
    9000 / 10000
]], columns=X.columns)


new_customer_scaled = scaler.transform(new_customer)


prediction = rf_model.predict(new_customer_scaled)


probability = rf_model.predict_proba(
    new_customer_scaled
)[0][1]

print("Prediction:", prediction[0])

print("Default Probability:",
      round(probability * 100, 2), "%")

