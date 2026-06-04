# Task 1: Exploring and Visualizing a Simple Dataset
# DevelopersHub Corporation - Data Science & Analytics Internship
# Objective: Understand how to read, summarize, and visualize a dataset
# Dataset: Iris Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------
# 1. Load and Understand the Dataset
# ---------------------------------------------------------------

df = pd.read_csv("IRIS.csv")

print("--- Dataset Overview ---")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 Rows:")
print(df.head())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nBasic Statistics:")
print(df.describe())

print("\nSpecies Distribution:")
print(df['species'].value_counts())

# ---------------------------------------------------------------
# 2. Scatter Plots - Relationships Between Variables
# ---------------------------------------------------------------

# Sepal Length vs Sepal Width
plt.figure(figsize=(7, 5))
sns.scatterplot(x='sepal_length', y='sepal_width', hue='species',
                data=df, palette=['steelblue', 'darkorange', 'seagreen'], s=60)
plt.title("Sepal Length vs Sepal Width by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.tight_layout()
plt.savefig("task1_chart1_sepal_scatter.png", dpi=150)
plt.close()
print("\nSaved: task1_chart1_sepal_scatter.png")

# Petal Length vs Petal Width
plt.figure(figsize=(7, 5))
sns.scatterplot(x='petal_length', y='petal_width', hue='species',
                data=df, palette=['steelblue', 'darkorange', 'seagreen'], s=60)
plt.title("Petal Length vs Petal Width by Species")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.tight_layout()
plt.savefig("task1_chart2_petal_scatter.png", dpi=150)
plt.close()
print("Saved: task1_chart2_petal_scatter.png")

# ---------------------------------------------------------------
# 3. Histograms - Data Distribution
# ---------------------------------------------------------------

numeric_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Feature Distributions by Species", fontsize=14)

colors = ['steelblue', 'darkorange', 'seagreen']
species_list = df['species'].unique()

for i, col in enumerate(numeric_cols):
    ax = axes[i // 2][i % 2]
    for species, color in zip(species_list, colors):
        subset = df[df['species'] == species]
        ax.hist(subset[col], bins=15, alpha=0.6, color=color,
                label=species.split('-')[1] if '-' in species else species)
    ax.set_title(col.replace('_', ' ').title())
    ax.set_xlabel("cm")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("task1_chart3_histograms.png", dpi=150)
plt.close()
print("Saved: task1_chart3_histograms.png")

# ---------------------------------------------------------------
# 4. Box Plots - Outliers and Spread
# ---------------------------------------------------------------

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle("Feature Spread and Outliers by Species", fontsize=13)

for i, col in enumerate(numeric_cols):
    data = [df[df['species'] == s][col].values for s in species_list]
    bp = axes[i].boxplot(data, patch_artist=True,
                         tick_labels=[s.split('-')[1] if '-' in s else s for s in species_list])
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[i].set_title(col.replace('_', ' ').title())
    axes[i].set_ylabel("cm")

plt.tight_layout()
plt.savefig("task1_chart4_boxplots.png", dpi=150)
plt.close()
print("Saved: task1_chart4_boxplots.png")

# ---------------------------------------------------------------
# 5. Correlation Heatmap
# ---------------------------------------------------------------

import numpy as np

corr = df[numeric_cols].corr()

plt.figure(figsize=(7, 5))
im = plt.imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1)
plt.colorbar(im)
labels = [c.replace('_', ' ').title() for c in numeric_cols]
plt.xticks(range(len(numeric_cols)), labels, rotation=20)
plt.yticks(range(len(numeric_cols)), labels)
for i in range(len(numeric_cols)):
    for j in range(len(numeric_cols)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center',
                 fontsize=9, fontweight='bold')
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("task1_chart5_correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: task1_chart5_correlation_heatmap.png")

# ---------------------------------------------------------------
# 6. Conclusion
# ---------------------------------------------------------------

print("""
--- Conclusion ---

  1. The Iris dataset contains 150 samples across 3 species,
     with 50 samples each — perfectly balanced.

  2. Iris-setosa is clearly separable from the other two species
     based on petal length and petal width alone.

  3. Iris-versicolor and Iris-virginica overlap slightly,
     making them harder to distinguish.

  4. Petal length and petal width are strongly correlated (r = 0.96),
     meaning they carry similar information.

  5. Sepal width has the least variance and the weakest correlation
     with other features.

  6. Box plots show that petal features have the widest spread
     across species, confirming they are the most useful features
     for classification.
""")
