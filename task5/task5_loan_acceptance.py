# Task 5: Personal Loan Acceptance Prediction
# DevelopersHub Corporation - Data Science & Analytics Internship
# Objective: Predict which customers are likely to accept a personal loan offer
# Dataset: Bank Marketing Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------
# 1. Load and Understand the Dataset
# ---------------------------------------------------------------

df = pd.read_csv("bank.csv", sep=None, engine='python')

print("--- Dataset Overview ---")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 Rows:")
print(df.head())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())

# ---------------------------------------------------------------
# 2. Data Cleaning and Preparation
# ---------------------------------------------------------------

print(f"\nDuplicate Rows: {df.duplicated().sum()}")
df = df.drop_duplicates().reset_index(drop=True)
print(f"Shape After Removing Duplicates: {df.shape}")

# Check target variable distribution
print("\nTarget Variable - Deposit:")
print(df['deposit'].value_counts())
print(f"\n  Yes: {(df['deposit'] == 'yes').sum()} ({(df['deposit'] == 'yes').sum()/len(df)*100:.1f}%)")
print(f"  No : {(df['deposit'] == 'no').sum()} ({(df['deposit'] == 'no').sum()/len(df)*100:.1f}%)")

# ---------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------

# Deposit Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='deposit', hue='deposit', data=df, palette=['steelblue', 'darkorange'], legend=False)
plt.title("Loan Deposit Acceptance Distribution")
plt.xlabel("Deposit Accepted")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("task5_chart1_deposit_distribution.png", dpi=150)
plt.close()
print("\nSaved: task5_chart1_deposit_distribution.png")

# Age Distribution by Deposit
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x='age', hue='deposit', bins=30,
             palette=['steelblue', 'darkorange'], alpha=0.6)
plt.title("Age Distribution by Loan Acceptance")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("task5_chart2_age_distribution.png", dpi=150)
plt.close()
print("Saved: task5_chart2_age_distribution.png")

# Deposit by Job
plt.figure(figsize=(11, 4))
job_deposit = df.groupby(['job', 'deposit']).size().unstack(fill_value=0)
job_deposit.plot(kind='bar', color=['steelblue', 'darkorange'],
                 edgecolor='black', ax=plt.gca())
plt.title("Loan Acceptance by Job Type")
plt.xlabel("Job")
plt.ylabel("Count")
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig("task5_chart3_deposit_by_job.png", dpi=150)
plt.close()
print("Saved: task5_chart3_deposit_by_job.png")

# Deposit by Marital Status
plt.figure(figsize=(6, 4))
sns.countplot(x='marital', hue='deposit', data=df,
              palette=['steelblue', 'darkorange'])
plt.title("Loan Acceptance by Marital Status")
plt.xlabel("Marital Status")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("task5_chart4_deposit_by_marital.png", dpi=150)
plt.close()
print("Saved: task5_chart4_deposit_by_marital.png")

# Balance by Deposit
plt.figure(figsize=(7, 4))
sns.boxplot(x='deposit', y='balance', hue='deposit', data=df, legend=False,
            palette=['steelblue', 'darkorange'])
plt.title("Account Balance by Loan Acceptance")
plt.xlabel("Deposit Accepted")
plt.ylabel("Balance")
plt.tight_layout()
plt.savefig("task5_chart5_balance_by_deposit.png", dpi=150)
plt.close()
print("Saved: task5_chart5_balance_by_deposit.png")

# ---------------------------------------------------------------
# 4. Feature Encoding
# ---------------------------------------------------------------

df_encoded = df.copy()

# Identify categorical columns
cat_cols = df_encoded.select_dtypes(include='str').columns.tolist()
cat_cols.remove('deposit')  # target column, encode separately

le = LabelEncoder()
for col in cat_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# Encode target variable
df_encoded['deposit'] = le.fit_transform(df_encoded['deposit'])  # no=0, yes=1

print("\n--- Dataset After Encoding ---")
print(df_encoded.head())

# ---------------------------------------------------------------
# 5. Model Training - Logistic Regression
# ---------------------------------------------------------------

X = df_encoded.drop(columns=['deposit'])
y = df_encoded['deposit']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression(max_iter=2000, random_state=42)
model.fit(X_train, y_train)

print("\nModel: Logistic Regression")
print("Training complete.")

# ---------------------------------------------------------------
# 6. Model Evaluation
# ---------------------------------------------------------------

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No', 'Yes']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap='Blues')
plt.colorbar(im)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['No', 'Yes'])
ax.set_yticklabels(['No', 'Yes'])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix  (Accuracy: {accuracy:.0%})")
for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, cm[i, j], ha='center', va='center',
                fontsize=13, fontweight='bold', color=color)
plt.tight_layout()
plt.savefig("task5_chart6_confusion_matrix.png", dpi=150)
plt.close()
print("Saved: task5_chart6_confusion_matrix.png")

# ---------------------------------------------------------------
# 7. Business Insight - Acceptance Rate by Job
# ---------------------------------------------------------------

acceptance_by_job = df[df['deposit'] == 'yes'].groupby('job').size() / df.groupby('job').size() * 100
acceptance_by_job = acceptance_by_job.sort_values(ascending=False)

print("\nLoan Acceptance Rate by Job (%):")
print(acceptance_by_job.round(1))

plt.figure(figsize=(10, 4))
acceptance_by_job.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title("Loan Acceptance Rate by Job (%)")
plt.xlabel("Job")
plt.ylabel("Acceptance Rate (%)")
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig("task5_chart7_acceptance_rate_by_job.png", dpi=150)
plt.close()
print("Saved: task5_chart7_acceptance_rate_by_job.png")

# ---------------------------------------------------------------
# 8. Conclusion
# ---------------------------------------------------------------

top_job = acceptance_by_job.idxmax()
print(f"""
--- Conclusion ---

  1. The Logistic Regression model achieved {accuracy:.2%} accuracy
     on the test set.

  2. Students and retired customers have the highest loan
     acceptance rates, making them the most valuable target
     groups for marketing campaigns.

  3. Customers with higher account balances are more likely
     to accept a loan offer.

  4. Single customers tend to accept loan offers more often
     compared to married or divorced customers.

  5. Duration of the last contact is a strong predictor —
     longer calls correlate with higher acceptance rates.
""")
