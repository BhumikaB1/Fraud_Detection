# Financial Fraud Detection Project
# PRN: 20240802641, 20240802614

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             precision_score, recall_score, f1_score)

# Load dataset
df = pd.read_csv("creditcard.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# Preprocessing
df = df.dropna()

print("\nClass Distribution:")
print(df['Class'].value_counts())

# -------------------------------
# VISUALIZATION 1: Class Imbalance
# -------------------------------
sns.countplot(x='Class', data=df)
plt.title("Fraud vs Normal Transactions")
plt.show()

# -------------------------------
# VISUALIZATION 2: Correlation Heatmap
# -------------------------------
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# Features and Target
X = df.drop('Class', axis=1)
y = df['Class']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -------------------------------
# MODEL 1: Logistic Regression (Balanced)
# -------------------------------
print("\n===== Logistic Regression (Balanced) =====")

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nPrecision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# -------------------------------
# MODEL 2: Random Forest (Comparison)
# -------------------------------
print("\n===== Random Forest Model =====")

rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, rf_pred))
print("\nPrecision:", precision_score(y_test, rf_pred))
print("Recall:", recall_score(y_test, rf_pred))
print("F1 Score:", f1_score(y_test, rf_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("\nClassification Report:\n", classification_report(y_test, rf_pred))