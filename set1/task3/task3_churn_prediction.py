# Task 3: Customer Churn Prediction (Bank Customers)
# DevelopersHub Corporation - Data Science & Analytics Internship
# Objective: Identify customers who are likely to leave the bank
# Dataset: Churn Modelling Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------
# 1. Load and Understand the Dataset
# ---------------------------------------------------------------

df = pd.read_csv("Churn_Modelling.csv")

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

# Drop columns that are not useful for prediction
df.drop(columns=['RowNumber', 'CustomerId', 'Surname'], inplace=True)

print("\n--- Dataset After Dropping Irrelevant Columns ---")
print(df.shape)

# ---------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------

# Churn Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Exited', hue='Exited', data=df, palette=['steelblue', 'tomato'], legend=False)
plt.title("Churn Distribution (0 = Stayed, 1 = Exited)")
plt.xlabel("Exited")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("task3_chart1_churn_distribution.png", dpi=150)
plt.close()
print("\nSaved: task3_chart1_churn_distribution.png")

# Churn by Geography
plt.figure(figsize=(7, 4))
sns.countplot(x='Geography', hue='Exited', data=df,
              palette=['steelblue', 'tomato'])
plt.title("Churn by Geography")
plt.xlabel("Geography")
plt.ylabel("Count")
plt.legend(title='Exited', labels=['Stayed', 'Exited'])
plt.tight_layout()
plt.savefig("task3_chart2_churn_by_geography.png", dpi=150)
plt.close()
print("Saved: task3_chart2_churn_by_geography.png")

# Churn by Gender
plt.figure(figsize=(6, 4))
sns.countplot(x='Gender', hue='Exited', data=df,
              palette=['steelblue', 'tomato'])
plt.title("Churn by Gender")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.legend(title='Exited', labels=['Stayed', 'Exited'])
plt.tight_layout()
plt.savefig("task3_chart3_churn_by_gender.png", dpi=150)
plt.close()
print("Saved: task3_chart3_churn_by_gender.png")

# Age Distribution by Churn
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x='Age', hue='Exited', bins=30,
             palette=['steelblue', 'tomato'], alpha=0.6)
plt.title("Age Distribution by Churn")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("task3_chart4_age_distribution.png", dpi=150)
plt.close()
print("Saved: task3_chart4_age_distribution.png")

# Balance by Churn
plt.figure(figsize=(7, 4))
sns.boxplot(x='Exited', y='Balance', hue='Exited', data=df, legend=False,
            palette=['steelblue', 'tomato'])
plt.title("Account Balance by Churn")
plt.xlabel("Exited (0 = Stayed, 1 = Exited)")
plt.ylabel("Balance")
plt.tight_layout()
plt.savefig("task3_chart5_balance_by_churn.png", dpi=150)
plt.close()
print("Saved: task3_chart5_balance_by_churn.png")

# ---------------------------------------------------------------
# 4. Feature Encoding
# ---------------------------------------------------------------

# Label encode Gender
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# One-Hot Encode Geography
df = pd.get_dummies(df, columns=['Geography'], drop_first=True)

print("\n--- Dataset After Encoding ---")
print(df.head())
print("Shape:", df.shape)

# ---------------------------------------------------------------
# 5. Model Training - Random Forest Classifier
# ---------------------------------------------------------------

X = df.drop(columns=['Exited'])
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nModel: Random Forest Classifier (100 trees)")
print("Training complete.")

# ---------------------------------------------------------------
# 6. Model Evaluation
# ---------------------------------------------------------------

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Stayed', 'Exited']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap='Blues')
plt.colorbar(im)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Stayed', 'Exited'])
ax.set_yticklabels(['Stayed', 'Exited'])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix  (Accuracy: {accuracy:.0%})")
for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, cm[i, j], ha='center', va='center',
                fontsize=13, fontweight='bold', color=color)
plt.tight_layout()
plt.savefig("task3_chart6_confusion_matrix.png", dpi=150)
plt.close()
print("Saved: task3_chart6_confusion_matrix.png")

# ---------------------------------------------------------------
# 7. Feature Importance
# ---------------------------------------------------------------

importances = model.feature_importances_
features = X.columns

print("\nFeature Importance:")
for feat, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True):
    print(f"  {feat:25s}: {imp:.4f}")

plt.figure(figsize=(8, 6))
sorted_idx = np.argsort(importances)
plt.barh([features[i] for i in sorted_idx], importances[sorted_idx],
         color='steelblue', edgecolor='black')
plt.xlabel("Importance Score")
plt.title("Feature Importance - Random Forest")
plt.tight_layout()
plt.savefig("task3_chart7_feature_importance.png", dpi=150)
plt.close()
print("Saved: task3_chart7_feature_importance.png")

# ---------------------------------------------------------------
# 8. Conclusion
# ---------------------------------------------------------------

print("""
--- Conclusion ---

  1. The Random Forest model achieved {:.2%} accuracy on the test set.

  2. Age is the most important feature — older customers tend to
     churn more frequently than younger ones.

  3. Customers from Germany have a noticeably higher churn rate
     compared to those from France and Spain.

  4. Customers with higher account balances are more likely to
     exit, which is somewhat counterintuitive.

  5. Being an active member significantly reduces churn probability.

  6. Gender encoded using Label Encoding; Geography used
     One-Hot Encoding to avoid ordinal bias.
""".format(accuracy))
