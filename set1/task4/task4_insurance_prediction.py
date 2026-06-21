# Task 4: Predicting Insurance Claim Amounts
# DevelopersHub Corporation - Data Science & Analytics Internship
# Objective: Estimate medical insurance charges based on personal data
# Dataset: Medical Cost Personal Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------
# 1. Load and Understand the Dataset
# ---------------------------------------------------------------

df = pd.read_csv("insurance.csv")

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
# 2. Data Cleaning
# ---------------------------------------------------------------

# No missing values in this dataset
# Check for duplicates
print(f"\nDuplicate Rows: {df.duplicated().sum()}")
df = df.drop_duplicates().reset_index(drop=True)
print(f"Shape After Removing Duplicates: {df.shape}")

# ---------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------

# Charges Distribution
plt.figure(figsize=(7, 4))
sns.histplot(df['charges'], bins=40, color='steelblue', kde=True)
plt.title("Distribution of Insurance Charges")
plt.xlabel("Charges ($)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("task4_chart1_charges_distribution.png", dpi=150)
plt.close()
print("\nSaved: task4_chart1_charges_distribution.png")

# Charges by Smoker Status
plt.figure(figsize=(6, 4))
sns.boxplot(x='smoker', y='charges', hue='smoker', data=df, legend=False,
            palette=['steelblue', 'tomato'])
plt.title("Insurance Charges by Smoking Status")
plt.xlabel("Smoker")
plt.ylabel("Charges ($)")
plt.tight_layout()
plt.savefig("task4_chart2_charges_by_smoker.png", dpi=150)
plt.close()
print("Saved: task4_chart2_charges_by_smoker.png")

# BMI vs Charges
plt.figure(figsize=(7, 4))
colors = df['smoker'].map({'yes': 'tomato', 'no': 'steelblue'})
plt.scatter(df['bmi'], df['charges'], c=colors, alpha=0.5, s=20)
plt.xlabel("BMI")
plt.ylabel("Charges ($)")
plt.title("BMI vs Insurance Charges (Red = Smoker)")
plt.tight_layout()
plt.savefig("task4_chart3_bmi_vs_charges.png", dpi=150)
plt.close()
print("Saved: task4_chart3_bmi_vs_charges.png")

# Age vs Charges
plt.figure(figsize=(7, 4))
plt.scatter(df['age'], df['charges'], c=colors, alpha=0.5, s=20)
plt.xlabel("Age")
plt.ylabel("Charges ($)")
plt.title("Age vs Insurance Charges (Red = Smoker)")
plt.tight_layout()
plt.savefig("task4_chart4_age_vs_charges.png", dpi=150)
plt.close()
print("Saved: task4_chart4_age_vs_charges.png")

# Charges by Region
plt.figure(figsize=(7, 4))
sns.boxplot(x='region', y='charges', data=df, color='steelblue')
plt.title("Insurance Charges by Region")
plt.xlabel("Region")
plt.ylabel("Charges ($)")
plt.tight_layout()
plt.savefig("task4_chart5_charges_by_region.png", dpi=150)
plt.close()
print("Saved: task4_chart5_charges_by_region.png")

# ---------------------------------------------------------------
# 4. Feature Encoding
# ---------------------------------------------------------------

le = LabelEncoder()
df['sex'] = le.fit_transform(df['sex'])          # female=0, male=1
df['smoker'] = le.fit_transform(df['smoker'])    # no=0, yes=1
df['region'] = le.fit_transform(df['region'])    # encoded 0-3

print("\n--- Dataset After Encoding ---")
print(df.head())

# ---------------------------------------------------------------
# 5. Correlation Analysis
# ---------------------------------------------------------------

print("\nCorrelation with Charges:")
print(df.corr()['charges'].sort_values(ascending=False).round(3))

plt.figure(figsize=(7, 5))
corr = df.corr()
im = plt.imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1)
plt.colorbar(im)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=30)
plt.yticks(range(len(corr.columns)), corr.columns)
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center', fontsize=8)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("task4_chart6_correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: task4_chart6_correlation_heatmap.png")

# ---------------------------------------------------------------
# 6. Model Training - Linear Regression
# ---------------------------------------------------------------

X = df.drop(columns=['charges'])
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel: Linear Regression")
print("Training complete.")

# ---------------------------------------------------------------
# 7. Model Evaluation
# ---------------------------------------------------------------

y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\nModel Evaluation:")
print(f"  Mean Absolute Error (MAE) : ${mae:,.2f}")
print(f"  Root Mean Squared Error   : ${rmse:,.2f}")
print(f"  R-squared Score           : {r2:.4f}")

# Actual vs Predicted Plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.5, color='steelblue', s=30)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         color='red', linewidth=1.5, linestyle='--', label='Perfect Prediction')
plt.xlabel("Actual Charges ($)")
plt.ylabel("Predicted Charges ($)")
plt.title(f"Actual vs Predicted Charges  (R2 = {r2:.2f})")
plt.legend()
plt.tight_layout()
plt.savefig("task4_chart7_actual_vs_predicted.png", dpi=150)
plt.close()
print("Saved: task4_chart7_actual_vs_predicted.png")

# ---------------------------------------------------------------
# 8. Conclusion
# ---------------------------------------------------------------

print(f"""
--- Conclusion ---

  1. The Linear Regression model achieved an R2 score of {r2:.2f},
     meaning it explains {r2*100:.1f}% of the variance in insurance charges.

  2. MAE of ${mae:,.2f} means predictions are off by about that
     amount on average.

  3. Smoker status is the most influential feature — smokers pay
     significantly higher insurance charges than non-smokers.

  4. BMI and age also positively correlate with charges, which
     aligns with real-world insurance pricing logic.

  5. Region and sex have very little impact on the charge amount.
""")
