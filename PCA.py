import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Step 0: Upload df
df = pd.read_csv("data/raw/original_vs_normalized.csv", dtype=str)

 # Find variables with reasonable completeness
zscore_cols = [col for col in df.columns if col.endswith('_zscore')]
completeness = (1 - df[zscore_cols].isnull().mean()) * 100
print("Variable completeness:")
print(completeness.sort_values(ascending=False))

# Keep variables with >70% completeness
good_vars = completeness[completeness > 70].index.tolist()
print(f"\nVariables with >70% completeness: {len(good_vars)}")

# Run PCA on subset
pca_data = df[good_vars].dropna()
print(f"Subset shape: {pca_data.shape}")

if pca_data.shape[0] > 0:
    pca = PCA()
    pca_result = pca.fit_transform(pca_data)

# # Step 1: Prepare your data
# # Get only the z-scored columns (your 45 variables)
# zscore_cols = [col for col in df.columns if col.endswith('_zscore')]
# print(f"Found {len(zscore_cols)} z-scored variables for PCA")
#
# # Create a clean dataset with no missing values
# pca_data = df[zscore_cols].dropna()
# print(f"Dataset shape after removing NaN: {pca_data.shape}")
#
# # Step 2: Optional - Additional standardization (though z-scores are already standardized)
# # scaler = StandardScaler()
# # pca_data_scaled = scaler.fit_transform(pca_data)
#
# # Step 3: Run PCA
# pca = PCA()
# pca_result = pca.fit_transform(pca_data)
#
# Step 4: Analyze results
print("\n=== PCA RESULTS ===")
print(f"Original variables: {pca_data.shape[1]}")
print(f"Principal components: {pca_result.shape[1]}")

# Explained variance
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance_ratio)

print(f"\nFirst 10 components explain:")
for i in range(min(10, len(explained_variance_ratio))):
    print(f"PC{i + 1}: {explained_variance_ratio[i]:.3f} ({explained_variance_ratio[i] * 100:.1f}%)")

print(f"\nCumulative variance explained:")
for i in [4, 9, 14, 19]:  # 5, 10, 15, 20 components
    if i < len(cumulative_variance):
        print(f"First {i + 1} components: {cumulative_variance[i]:.3f} ({cumulative_variance[i] * 100:.1f}%)")

# Step 5: Determine optimal number of components
# Method 1: Kaiser criterion (eigenvalues > 1)
eigenvalues = pca.explained_variance_
n_kaiser = np.sum(eigenvalues > 1)
print(f"\nKaiser criterion suggests {n_kaiser} components (eigenvalues > 1)")

# Method 2: 80% or 90% variance explained
n_80 = np.argmax(cumulative_variance >= 0.80) + 1
n_90 = np.argmax(cumulative_variance >= 0.90) + 1
print(f"Components needed for 80% variance: {n_80}")
print(f"Components needed for 90% variance: {n_90}")

# Step 6: Visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Scree plot
axes[0, 0].plot(range(1, min(21, len(explained_variance_ratio) + 1)),
                explained_variance_ratio[:20], 'bo-')
axes[0, 0].set_xlabel('Principal Component')
axes[0, 0].set_ylabel('Explained Variance Ratio')
axes[0, 0].set_title('Scree Plot (First 20 Components)')
axes[0, 0].grid(True)

# Cumulative variance plot
axes[0, 1].plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'ro-')
axes[0, 1].axhline(y=0.8, color='g', linestyle='--', label='80%')
axes[0, 1].axhline(y=0.9, color='b', linestyle='--', label='90%')
axes[0, 1].set_xlabel('Number of Components')
axes[0, 1].set_ylabel('Cumulative Explained Variance')
axes[0, 1].set_title('Cumulative Explained Variance')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Component loadings heatmap (first 8 components)
loadings = pca.components_[:8, :].T  # Transpose for variables as rows
loadings_df = pd.DataFrame(loadings,
                           columns=[f'PC{i + 1}' for i in range(8)],
                           index=[col.replace('_zscore', '') for col in pca_data.columns])

sns.heatmap(loadings_df, annot=False, cmap='RdBu_r', center=0,
            ax=axes[1, 0], cbar_kws={'label': 'Loading'})
axes[1, 0].set_title('Component Loadings (First 8 PCs)')
axes[1, 0].set_xlabel('Principal Component')

# PC1 vs PC2 scatter (if you have country/time identifiers)
axes[1, 1].scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.6)
axes[1, 1].set_xlabel(f'PC1 ({explained_variance_ratio[0] * 100:.1f}% variance)')
axes[1, 1].set_ylabel(f'PC2 ({explained_variance_ratio[1] * 100:.1f}% variance)')
axes[1, 1].set_title('PC1 vs PC2 Scatter Plot')
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()

# Step 7: Get component loadings for interpretation
print("\n=== TOP LOADINGS FOR FIRST 3 COMPONENTS ===")
for i in range(3):
    print(f"\nPrincipal Component {i + 1} (explains {explained_variance_ratio[i] * 100:.1f}% variance):")

    # Get loadings for this component
    component_loadings = pd.DataFrame({
        'Variable': [col.replace('_zscore', '') for col in pca_data.columns],
        'Loading': pca.components_[i, :]
    })

    # Sort by absolute loading value
    component_loadings['Abs_Loading'] = np.abs(component_loadings['Loading'])
    top_loadings = component_loadings.sort_values('Abs_Loading', ascending=False).head(10)

    for _, row in top_loadings.iterrows():
        print(f"  {row['Variable']}: {row['Loading']:.3f}")

# Step 8: Create reduced dataset with optimal number of components
optimal_n_components = n_90  # Use 90% variance threshold
pca_optimal = PCA(n_components=optimal_n_components)
pca_reduced = pca_optimal.fit_transform(pca_data)

# Create DataFrame with principal components
pca_df = pd.DataFrame(pca_reduced,
                      columns=[f'PC{i + 1}' for i in range(optimal_n_components)],
                      index=pca_data.index)

# Add country and year information back to the PCA results
# Merge with original dataframe to get Country and Year
pca_df = pca_df.reset_index()  # Reset index to make it a column
pca_df = pca_df.merge(df[['REFERENCE_AREA', 'TIME_PERIOD']].drop_duplicates(),
                      left_on='index',
                      right_index=True,
                      how='left')

# Rename columns for clarity
pca_df = pca_df.rename(columns={
    'REFERENCE_AREA': 'Country',
    'TIME_PERIOD': 'Year'
})

# Reorder columns: Country, Year, then PCs
pc_columns = [f'PC{i + 1}' for i in range(optimal_n_components)]
pca_df = pca_df[['Country', 'Year'] + pc_columns]

print(f"\n=== REDUCED DATASET ===")
print(f"Original: {pca_data.shape[1]} variables")
print(f"Reduced: {optimal_n_components} principal components")
print(f"Variance retained: {pca_optimal.explained_variance_ratio_.sum() * 100:.1f}%")
print(f"\nDataset preview:")
print(pca_df.head())

# Step 9: Save results
pca_df.to_csv('data/pca_components.csv', index=False)
loadings_full = pd.DataFrame(pca_optimal.components_.T,
                             columns=[f'PC{i + 1}' for i in range(optimal_n_components)],
                             index=[col.replace('_zscore', '') for col in pca_data.columns])
loadings_full.to_csv('data/pca_loadings.csv')

print("\nFiles saved:")
print("- pca_components.csv: Principal component scores with Country and Year")
print("- pca_loadings.csv: Variable loadings on each component")