import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

print(" Welcome to Smart Data Analyzer")


file_path = input("Enter the path of your CSV file: ")

if not os.path.exists(file_path):
    print(" File not found. Please check the path.")
    exit()

df = pd.read_csv(file_path)
print("\n Dataset loaded successfully!")
print(f"Dataset shape: {df.shape[0]} rows  {df.shape[1]} columns\n")

print(" Cleaning dataset")

for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col].fillna(df[col].mean(), inplace=True)
    else:
        df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown", inplace=True)

before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)

print(f"Removed {before - after} duplicate rows.")
print("Missing values handled successfully.\n")

print(" Summary Statistics:")
numeric_cols = df.select_dtypes(include=[np.number])

summary = pd.DataFrame({
    "Mean": numeric_cols.mean(),
    "Median": numeric_cols.median(),
    "Mode": numeric_cols.mode().iloc[0],
    "Std Dev": numeric_cols.std()
})
print(summary)

print("\n Correlation between numeric columns:")
corr_matrix = numeric_cols.corr()
print(corr_matrix)

print("\n NumPy Insights:")

col_max = np.max(numeric_cols, axis=0)
col_min = np.min(numeric_cols, axis=0)
col_var = np.var(numeric_cols, axis=0)

print("Column-wise Maximum:\n", col_max)
print("\nColumn-wise Minimum:\n", col_min)
print("\nColumn-wise Variance:\n", col_var)


normalized_df = (numeric_cols - numeric_cols.min()) / (numeric_cols.max() - numeric_cols.min())
print("\n Normalized Data (first 5 rows):")
print(normalized_df.head())

output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

cleaned_path = os.path.join(output_folder, "cleaned_data.csv")
df.to_csv(cleaned_path, index=False)
print(f"\n Cleaned dataset saved to: {cleaned_path}")

print("\n Generating Visualizations")

plt.figure(figsize=(8, 6))
plt.imshow(corr_matrix, cmap='coolwarm', interpolation='nearest')
plt.colorbar(label='Correlation')
plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=45)
plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "correlation_heatmap.png"))
plt.close()

for col in numeric_cols.columns:
    plt.figure(figsize=(8, 5))
    plt.hist(df[col], bins=15, color='skyblue', edgecolor='black')
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f"histogram_{col}.png"))
    plt.close()

plt.figure(figsize=(10, 6))
summary["Mean"].plot(kind='bar', color='orange', edgecolor='black')
plt.title("Average (Mean) of Numeric Columns")
plt.ylabel("Mean Value")
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "summary_bar_chart.png"))
plt.close()

print(f"Cleaned data and charts are available in: {os.path.abspath(output_folder)}")
