# Task 2: Credit Risk Prediction
# DevelopersHub Corporation - Data Science & Analytics Internship
# Objective: Predict whether a loan applicant is likely to default on a loan
# Dataset: Loan Prediction Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------
# 1. Load and Understand the Dataset
# ---------------------------------------------------------------

df = pd.read_csv("train.csv")

print("--- Dataset Overview ---")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 Rows:")
print(df.head())
print("\nData Types:")
print(df.dtypes)

# ---------------------------------------------------------------
# 2. Data Cleaning - Handle Missing Values
# ---------------------------------------------------------------

print("\n--- Missing Values Before Cleaning ---")
print(df.isnull().sum())

# Fill missing categorical columns with mode
categorical_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Loan_Amount_Term', 'Credit_History']
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Fill missing numerical column with median
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

print("\n--- Missing Values After Cleaning ---")
print(df.isnull().sum())

# Drop Loan_ID as it is not a useful feature
df.drop(columns=['Loan_ID'], inplace=True)

# ---------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------

# Loan Status Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Loan_Status', hue='Loan_Status', data=df, palette=['steelblue', 'darkorange'], legend=False)
plt.title("Loan Status Distribution")
plt.xlabel("Loan Status (Y = Approved, N = Rejected)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("task2_chart1_loan_status.png", dpi=150)
plt.close()
print("\nSaved: task2_chart1_loan_status.png")

# Loan Amount Distribution
plt.figure(figsize=(7, 4))
sns.histplot(df['LoanAmount'], bins=30, color='steelblue', kde=True)
plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("task2_chart2_loan_amount.png", dpi=150)
plt.close()
print("Saved: task2_chart2_loan_amount.png")

# Applicant Income vs Loan Status
plt.figure(figsize=(7, 4))
sns.boxplot(x='Loan_Status', y='ApplicantIncome', hue='Loan_Status', data=df, legend=False,
            palette=['steelblue', 'darkorange'])
plt.title("Applicant Income by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Applicant Income")
plt.tight_layout()
plt.savefig("task2_chart3_income_vs_status.png", dpi=150)
plt.close()
print("Saved: task2_chart3_income_vs_status.png")

# Education vs Loan Status
plt.figure(figsize=(6, 4))
sns.countplot(x='Education', hue='Loan_Status', data=df,
              palette=['steelblue', 'darkorange'])
plt.title("Loan Status by Education Level")
plt.xlabel("Education")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("task2_chart4_education_vs_status.png", dpi=150)
plt.close()
print("Saved: task2_chart4_education_vs_status.png")

# ---------------------------------------------------------------
# 4. Feature Encoding
# ---------------------------------------------------------------

# Encode all categorical columns using LabelEncoder
le = LabelEncoder()
cat_cols = ['Gender', 'Married', 'Dependents', 'Education',
            'Self_Employed', 'Property_Area', 'Loan_Status']

for col in cat_cols:
    df[col] = le.fit_transform(df[col])

print("\n--- Dataset After Encoding ---")
print(df.head())

# ---------------------------------------------------------------
# 5. Model Training - Decision Tree Classifier
# ---------------------------------------------------------------

X = df.drop(columns=['Loan_Status'])
y = df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

print("\nModel: Decision Tree Classifier (max_depth=5)")
print("Training complete.")

# ---------------------------------------------------------------
# 6. Model Evaluation
# ---------------------------------------------------------------

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Rejected', 'Approved']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap='Blues')
plt.colorbar(im)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Rejected', 'Approved'])
ax.set_yticklabels(['Rejected', 'Approved'])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix  (Accuracy: {accuracy:.0%})")
for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, cm[i, j], ha='center', va='center',
                fontsize=13, fontweight='bold', color=color)
plt.tight_layout()
plt.savefig("task2_chart5_confusion_matrix.png", dpi=150)
plt.close()
print("Saved: task2_chart5_confusion_matrix.png")

# ---------------------------------------------------------------
# 7. Feature Importance
# ---------------------------------------------------------------

importances = model.feature_importances_
features = X.columns

print("\nFeature Importance:")
for feat, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True):
    print(f"  {feat:20s}: {imp:.4f}")

plt.figure(figsize=(8, 5))
sorted_idx = np.argsort(importances)
plt.barh([features[i] for i in sorted_idx], importances[sorted_idx],
         color='steelblue', edgecolor='black')
plt.xlabel("Importance Score")
plt.title("Feature Importance - Decision Tree")
plt.tight_layout()
plt.savefig("task2_chart6_feature_importance.png", dpi=150)
plt.close()
print("Saved: task2_chart6_feature_importance.png")

# ---------------------------------------------------------------
# 8. Conclusion
# ---------------------------------------------------------------

print("""
--- Conclusion ---

  1. The Decision Tree model achieved {:.2%} accuracy on the test set.

  2. Credit History is the most important feature in predicting
     loan approval, which makes intuitive sense.

  3. Applicants with a good credit history are much more likely
     to get their loan approved.

  4. Education level also plays a role — graduates tend to have
     higher approval rates.

  5. Missing values were handled using mode for categorical
     columns and median for numerical ones.
""".format(accuracy))
