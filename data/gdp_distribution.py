import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

df_long=pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\eu_gdp_per_cap_ppp.csv')

# Set style
sns.set_style("whitegrid")
# plt.figure(figsize=(12, 6))

# # Create histogram
# plt.hist(df_long['GDP_PER_CAP'].dropna(), bins=50, edgecolor='black', alpha=0.7)
# plt.xlabel('GDP per Capita', fontsize=12)
# plt.ylabel('Frequency', fontsize=12)
# plt.title('Distribution of GDP per Capita', fontsize=14, fontweight='bold')
# plt.grid(axis='y', alpha=0.3)
#
# # Add statistics
# mean_val = df_long['GDP_PER_CAP'].mean()
# median_val = df_long['GDP_PER_CAP'].median()
# plt.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: ${mean_val:,.0f}')
# plt.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: ${median_val:,.0f}')
# plt.legend()
#
# plt.tight_layout()
# plt.show()
#
# # Print summary statistics
# print("=== GDP per Capita Distribution ===")
# print(df_long['GDP_PER_CAP'].describe())
# print(f"\nSkewness: {df_long['GDP_PER_CAP'].skew():.2f}")
# print(f"Missing values: {df_long['GDP_PER_CAP'].isnull().sum()}")

# LOG GDP and compare with the original data

# Create log-transformed variable
df_long['LOG_GDP_PER_CAP'] = np.log(df_long['GDP_PER_CAP'])

# Compare distributions
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Original
axes[0].hist(df_long['GDP_PER_CAP'].dropna(), bins=50, edgecolor='black', alpha=0.7)
axes[0].set_xlabel('GDP per Capita')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Original Distribution (Right-Skewed)')
axes[0].axvline(df_long['GDP_PER_CAP'].mean(), color='red', linestyle='--', label='Mean')
axes[0].axvline(df_long['GDP_PER_CAP'].median(), color='green', linestyle='--', label='Median')
axes[0].legend()

# Log-transformed
axes[1].hist(df_long['LOG_GDP_PER_CAP'].dropna(), bins=50, edgecolor='black', alpha=0.7, color='orange')
axes[1].set_xlabel('Log(GDP per Capita)')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Log-Transformed Distribution')
axes[1].axvline(df_long['LOG_GDP_PER_CAP'].mean(), color='red', linestyle='--', label='Mean')
axes[1].axvline(df_long['LOG_GDP_PER_CAP'].median(), color='green', linestyle='--', label='Median')
axes[1].legend()

plt.tight_layout()
plt.show()

# Compare skewness
print(f"Original skewness: {df_long['GDP_PER_CAP'].skew():.2f}")
print(f"Log-transformed skewness: {df_long['LOG_GDP_PER_CAP'].skew():.2f}")
print(f"\nCloser to 0 = more normal distribution")

# Save results to CSV
df_long.to_csv(r'D:\SC_GRP\git_clone/data/analysis/eu_log_gdp_per_cap_ppp.csv')