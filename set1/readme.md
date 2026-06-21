# DevelopersHub Corporation - Data Science & Analytics Internship

## Overview
This repository contains completed tasks for the Data Science & Analytics Internship at DevelopersHub Corporation. Each task focuses on a different real-world data science problem using Python.

---

## Task 1: Exploring and Visualizing the Iris Dataset
**File:** `task1/task1_iris_visualization.py`  
**Dataset:** Iris Dataset (`IRIS.csv`)

**Objective:** Understand how to read, summarize, and visualize a dataset.

**Approach:**
- Loaded the dataset using pandas and inspected shape, columns, and data types
- Created scatter plots to analyze relationships between sepal and petal features
- Plotted histograms to examine the distribution of each feature per species
- Used box plots to detect outliers and understand the spread of values
- Generated a correlation heatmap to identify relationships between features

**Results:**
- Iris-setosa is clearly separable from the other two species based on petal dimensions
- Petal length and petal width are strongly correlated (r = 0.96)
- Sepal width has the least variance and contributes the least to species separation

---

## Task 2: Credit Risk Prediction
**File:** `task2/task2_credit_risk.py`  
**Dataset:** Loan Prediction Dataset (`train.csv`)

**Objective:** Predict whether a loan applicant is likely to default on a loan.

**Approach:**
- Handled missing values using mode for categorical columns and median for numerical columns
- Visualized loan amount distribution, income vs loan status, and education vs approval rate
- Trained a Decision Tree Classifier (max_depth=5)
- Evaluated using accuracy score, classification report, and confusion matrix

**Results:**
- Test Accuracy: **74.80%**
- Credit History is the most important feature by far
- Applicants with good credit history are significantly more likely to get approved

---

## Task 3: Customer Churn Prediction
**File:** `task3/task3_churn_prediction.py`  
**Dataset:** Churn Modelling Dataset (`Churn_Modelling.csv`)

**Objective:** Identify bank customers who are likely to leave.

**Approach:**
- Dropped irrelevant columns (RowNumber, CustomerId, Surname)
- Label encoded Gender; One-Hot encoded Geography to avoid ordinal bias
- Trained a Random Forest Classifier (100 trees)
- Analyzed feature importance to understand churn drivers

**Results:**
- Test Accuracy: **86.60%**
- Age is the strongest predictor of churn
- German customers churn at a higher rate than French or Spanish customers
- Active members are much less likely to leave

---

## Task 4: Predicting Insurance Claim Amounts
**File:** `task4/task4_insurance_prediction.py`  
**Dataset:** Medical Cost Personal Dataset (`insurance.csv`)

**Objective:** Estimate medical insurance charges based on personal data.

**Approach:**
- Removed 1 duplicate row
- Visualized impact of smoking status, BMI, and age on charges
- Label encoded sex, smoker, and region columns
- Trained a Linear Regression model
- Evaluated using MAE, RMSE, and R-squared

**Results:**
- R-squared Score: **0.81** (model explains 81% of variance in charges)
- MAE: **$4,182**
- Smoker status is by far the most influential feature
- Non-smokers pay significantly lower charges regardless of BMI or age

---

## Task 5: Personal Loan Acceptance Prediction
**File:** `task5/task5_loan_acceptance.py`  
**Dataset:** Bank Marketing Dataset (`bank.csv`)

**Objective:** Predict which customers are likely to accept a personal loan offer.

**Approach:**
- Explored features like age, job, marital status, and account balance
- Label encoded all categorical columns
- Scaled features using StandardScaler before training
- Trained a Logistic Regression model
- Analyzed acceptance rates by job type for business insights

**Results:**
- Test Accuracy: **79.00%**
- Students (74.7%) and retired customers (66.3%) have the highest acceptance rates
- Longer call duration strongly correlates with acceptance
- Single customers accept offers more often than married ones

---

## Tools and Libraries Used
- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
