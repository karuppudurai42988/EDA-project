import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("cleaned_data.csv")
print("Shape (rows, cols):", df.shape)
print("\nData types:\n", df.dtypes.value_counts())
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(exclude=np.number).columns

# 2. Statistical summaries
if len(num_cols) > 0:
  summary = df[num_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
  print("\nNumeric Summary:\n", summary.head(15))

if len(cat_cols) > 0:
  print("\nTop categories in", cat_cols[0], ":\n", df[cat_cols[0]].value_counts().head(10))

sns.set_theme(style="whitegrid")

# 3. Boxplots for outlier & spread check on first few numeric columns
if len(num_cols) > 0:
  cols_to_plot = num_cols[: min(6, len(num_cols))]
  plt.figure(figsize=(10, 5))
  sns.boxplot(data=df[cols_to_plot], orient="h")
  plt.title("Spread & Outliers Across Key Numeric Features")
  plt.tight_layout()
  plt.savefig("eda_boxplots.png", dpi=300)
  plt.close()

# 4. Top correlations & clean heatmap (without cluttered text when many columns exist)
if len(num_cols) >= 2:
  corr = df[num_cols].corr()

  # Extract top absolute correlations (excluding self-correlation)
  corr_pairs = (
      corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
      .stack()
      .reset_index()
  )
  corr_pairs.columns = ["Feature_1", "Feature_2", "Correlation"]
  corr_pairs["Abs_Corr"] = corr_pairs["Correlation"].abs()
  top_corr = corr_pairs.sort_values("Abs_Corr", ascending=False).head(10)
  print("\nTop Feature Correlations:\n", top_corr[["Feature_1", "Feature_2", "Correlation"]])

  plt.figure(figsize=(9, 7))
  show_annot = len(num_cols) <= 12
  sns.heatmap(corr, annot=show_annot, fmt=".2f", cmap="coolwarm", center=0)
  plt.title("Correlation Matrix")
  plt.tight_layout()
  plt.savefig("eda_correlation.png", dpi=300)
  plt.close()

print("\nEDA script finished!")