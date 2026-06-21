# Task 5: Interactive Business Dashboard in Streamlit

## Task Objective
Develop an interactive dashboard for analyzing sales, profit, and segment-wise
performance.

## Dataset
Global Superstore Dataset (`superstore.csv`) — order-level retail transactions with
Sales, Profit, Region, Category, Sub-Category, and Customer details.

## Approach
1. Cleaned and prepared the dataset (it had no missing values or duplicates; only the
   date columns needed converting to datetime).
2. Explored sales and profit by Category and Region, monthly sales trend, and top
   customers in a Jupyter notebook.
3. Built an interactive Streamlit dashboard (`app.py`) with:
   - Sidebar filters for Region, Category, and Sub-Category
   - KPI cards for Total Sales, Total Profit, Total Orders, and Profit Margin
   - Charts for Sales/Profit by Category, monthly sales trend, Top 5 Customers by Sales,
     and Sales by Sub-Category

## How to Run the Dashboard
```
pip install streamlit pandas matplotlib seaborn
streamlit run app.py
```

## Results and Findings
- Technology and Office Supplies drive a large share of sales, but profit margins vary
  noticeably by category.
- Sales fluctuate month to month rather than following a flat trend.
- A small number of customers contribute a disproportionate share of total sales.

## Files
- `app.py` — Streamlit dashboard
- `Task5_Superstore_EDA.ipynb` — data cleaning and EDA notebook behind the dashboard
- `superstore.csv` — dataset used
