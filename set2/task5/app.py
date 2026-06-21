"""
Task 5: Interactive Business Dashboard in Streamlit
DevelopersHub Corporation - Data Science & Analytics Advanced Tasks
Dataset: Global Superstore Dataset

Run with: streamlit run app.py
"""

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

st.set_page_config(page_title="Superstore Sales Dashboard", layout="wide")


# ---------- Load and clean data ----------
@st.cache_data
def load_data():
    df = pd.read_csv("superstore.csv")
    df["Order.Date"] = pd.to_datetime(df["Order.Date"])
    df = df.dropna(subset=["Sales", "Profit", "Region", "Category", "Sub.Category"])
    return df


df = load_data()

st.title("Global Superstore - Sales & Profit Dashboard")
st.markdown(
    "Interactive dashboard for analyzing sales, profit, and segment-wise performance "
    "across the Global Superstore dataset."
)

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")

regions = sorted(df["Region"].unique())
selected_regions = st.sidebar.multiselect("Region", regions, default=regions)

categories = sorted(df["Category"].unique())
selected_categories = st.sidebar.multiselect("Category", categories, default=categories)

filtered_subcats = sorted(df[df["Category"].isin(selected_categories)]["Sub.Category"].unique())
selected_subcats = st.sidebar.multiselect("Sub-Category", filtered_subcats, default=filtered_subcats)

filtered_df = df[
    df["Region"].isin(selected_regions)
    & df["Category"].isin(selected_categories)
    & df["Sub.Category"].isin(selected_subcats)
]

if filtered_df.empty:
    st.warning("No data matches the selected filters. Try widening your selection.")
    st.stop()

# ---------- KPIs ----------
total_sales = filtered_df["Sales"].sum()
total_profit = filtered_df["Profit"].sum()
total_orders = filtered_df["Order.ID"].nunique()
profit_margin = (total_profit / total_sales * 100) if total_sales else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Sales", f"${total_sales:,.0f}")
col2.metric("Total Profit", f"${total_profit:,.0f}")
col3.metric("Total Orders", f"{total_orders:,}")
col4.metric("Profit Margin", f"{profit_margin:.1f}%")

st.markdown("---")

# ---------- Charts ----------
left, right = st.columns(2)

with left:
    st.subheader("Sales by Category")
    cat_sales = filtered_df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(x=cat_sales.values, y=cat_sales.index, ax=ax, palette="Blues_d")
    ax.set_xlabel("Sales")
    ax.set_ylabel("")
    st.pyplot(fig)

with right:
    st.subheader("Profit by Category")
    cat_profit = filtered_df.groupby("Category")["Profit"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    colors = ["seagreen" if v >= 0 else "indianred" for v in cat_profit.values]
    sns.barplot(x=cat_profit.values, y=cat_profit.index, ax=ax, palette=colors)
    ax.set_xlabel("Profit")
    ax.set_ylabel("")
    st.pyplot(fig)

st.markdown("---")

st.subheader("Monthly Sales Trend")
monthly = filtered_df.set_index("Order.Date")["Sales"].resample("ME").sum()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(monthly.index, monthly.values, marker="o", markersize=3)
ax.set_ylabel("Sales")
ax.set_xlabel("Month")
st.pyplot(fig)

st.markdown("---")

st.subheader("Top 5 Customers by Sales")
top_customers = (
    filtered_df.groupby("Customer.Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
)
fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(x=top_customers.values, y=top_customers.index, ax=ax, palette="Oranges_d")
ax.set_xlabel("Sales")
ax.set_ylabel("")
st.pyplot(fig)

st.markdown("---")

st.subheader("Sales by Sub-Category")
subcat_sales = (
    filtered_df.groupby("Sub.Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)
fig, ax = plt.subplots(figsize=(11, 5))
sns.barplot(x=subcat_sales.values, y=subcat_sales.index, ax=ax, palette="viridis")
ax.set_xlabel("Sales")
ax.set_ylabel("")
st.pyplot(fig)

st.markdown("---")
st.caption("Use the filters in the sidebar to drill down by Region, Category, and Sub-Category.")
