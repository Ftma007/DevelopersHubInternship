# Task 2: Customer Segmentation Using Unsupervised Learning

## Task Objective
Cluster mall customers based on their spending habits and propose marketing strategies
tailored to each segment.

## Dataset
Mall Customers Dataset (`Mall_Customers.csv`) — 200 customers with Age, Annual Income,
Gender, and Spending Score.

## Approach
1. Loaded and explored the dataset (no missing values or duplicates).
2. Performed EDA on Age, Income, Spending Score, and Gender distributions.
3. Scaled the numeric features (Age, Income, Spending Score) with StandardScaler.
4. Used the Elbow Method to find the optimal number of clusters (k = 5).
5. Applied K-Means clustering with k = 5.
6. Used PCA and t-SNE to visualize the clusters in 2D.
7. Profiled each cluster by average Age/Income/Spending Score and proposed a marketing
   strategy for each segment.

## Results and Findings
- 5 customer segments were identified, ranging from high-income/high-spending "premium"
  customers to low-income/low-spending "budget-conscious" customers.
- Both PCA and t-SNE confirm that the clusters are well separated, supporting the
  validity of the k = 5 choice.
- Segment profiles and suggested marketing strategies are detailed at the end of the
  notebook.

## Files
- `Task2_Customer_Segmentation.ipynb` — full notebook with EDA, clustering, and analysis
- `Mall_Customers.csv` — dataset used
