# import os
# print("Current working directory:", os.getcwd())
# print("Files in data/:", os.listdir("data/"))
import pandas as pd
import numpy as np

df = pd.read_csv(r'D:\SC_GRP\git_clone\data\raw\original_vs_normalized.csv') #("D:\SC_GRP\git_clone\data\original_vs_normalized.csv")
countries = df["REFERENCE_AREA"].unique()
# print(countries)

# Define land border relationships
# Format: country: [list of neighboring countries]
borders = {
    'Austria': ['Czechia', 'Germany', 'Hungary', 'Italy', 'Slovenia', 'Slovak Republic'],
    'Belgium': ['France', 'Germany', 'Luxembourg', 'Netherlands'],
    'Bulgaria': ['Greece', 'Romania'],
    'Czechia': ['Austria', 'Germany', 'Poland', 'Slovak Republic'],
    'Germany': ['Austria', 'Belgium', 'Czechia', 'Denmark', 'France', 'Luxembourg', 'Netherlands', 'Poland'],
    'Denmark': ['Germany', 'Sweden'],  # Sweden via Øresund Bridge
    'Spain': ['France', 'Portugal'],
    'Estonia': ['Latvia'],
    'Finland': ['Norway', 'Sweden'],
    'France': ['Belgium', 'Germany', 'Italy', 'Luxembourg', 'Spain'],
    'Greece': ['Bulgaria'],
    'Croatia': ['Hungary', 'Slovenia'],
    'Hungary': ['Austria', 'Croatia', 'Romania', 'Slovak Republic', 'Slovenia'],
    'Ireland': [],  # No land borders (island)
    'Italy': ['Austria', 'France', 'Slovenia'],
    'Lithuania': ['Latvia', 'Poland'],
    'Luxembourg': ['Belgium', 'France', 'Germany'],
    'Latvia': ['Estonia', 'Lithuania'],
    'Netherlands': ['Belgium', 'Germany'],
    'Norway': ['Finland', 'Sweden'],
    'Poland': ['Czechia', 'Germany', 'Lithuania', 'Slovak Republic'],
    'Portugal': ['Spain'],
    'Romania': ['Bulgaria', 'Hungary'],
    'Slovak Republic': ['Austria', 'Czechia', 'Hungary', 'Poland'],
    'Slovenia': ['Austria', 'Croatia', 'Hungary', 'Italy'],
    'Sweden': ['Denmark', 'Finland', 'Norway']
}

# Create the spatial weights matrix W
n = len(countries)
W = np.zeros((n, n))

# Fill the matrix
for i, country_i in enumerate(countries):
    for j, country_j in enumerate(countries):
        if i != j:  # Don't mark a country as its own neighbor
            if country_j in borders.get(country_i, []):
                W[i, j] = 1

# Create DataFrame for better visualization
W_df = pd.DataFrame(W, index=countries, columns=countries, dtype=int)

# Display the matrix
print("Spatial Weights Matrix (W):")
print(W_df)
print(f"\nMatrix shape: {W_df.shape}")

# Verify symmetry (border relationships should be reciprocal)
is_symmetric = np.allclose(W, W.T)
print(f"Matrix is symmetric: {is_symmetric}")

if not is_symmetric:
    print("\nWARNING: Matrix is not symmetric! Checking asymmetric relationships:")
    for i in range(n):
        for j in range(i+1, n):
            if W[i, j] != W[j, i]:
                print(f"  {countries[i]} -> {countries[j]}: {W[i, j]}, but {countries[j]} -> {countries[i]}: {W[j, i]}")

# Show number of neighbors for each country
neighbors_count = W_df.sum(axis=1)
print("\nNumber of neighbors per country:")
print(neighbors_count.sort_values(ascending=False))

# Row-standardize the matrix (common in spatial econometrics)
# Each row sums to 1 (weights represent average influence of neighbors)
W_row_std = W.copy()
row_sums = W.sum(axis=1)
for i in range(n):
    if row_sums[i] > 0:  # Avoid division by zero for countries with no neighbors
        W_row_std[i, :] = W[i, :] / row_sums[i]

W_row_std_df = pd.DataFrame(W_row_std, index=countries, columns=countries)

print("\n" + "="*80)
print("Row-standardized Spatial Weights Matrix (W_row_std):")
print("(Each row sums to 1 - used in most SAR models)")
print(W_row_std_df)

# Verify row sums = 1 (except for Ireland which has no neighbors)
print("\nRow sums (should be 1.0 except for isolated countries):")
print(W_row_std_df.sum(axis=1))

# Save to CSV files
W_df.to_csv(r'D:\SC_GRP\git_clone/data/analysis/spatial_weights_binary.csv')
W_row_std_df.to_csv(r'D:\SC_GRP\git_clone/data/analysis/spatial_weights_row_standardized.csv')

print("\n" + "="*80)
print("Files saved:")
print("- spatial_weights_binary.csv: Binary adjacency matrix (0/1)")
print("- spatial_weights_row_standardized.csv: Row-standardized weights")

# Export as numpy array for direct use in SAR models
np.save(r'D:\SC_GRP\git_clone/data/analysis/spatial_weights_W.npy', W)
np.save(r'D:\SC_GRP\git_clone/data/analysis/spatial_weights_W_row_std.npy', W_row_std)

print("- spatial_weights_W.npy: Binary matrix (numpy format)")
print("- spatial_weights_W_row_std.npy: Row-standardized matrix (numpy format)")

# Summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS:")
print(f"Total countries: {n}")
print(f"Total land borders: {int(W.sum() / 2)}")  # Divide by 2 because each border counted twice
print(f"Countries with no land borders: {(neighbors_count == 0).sum()}")
print(f"Most connected country: {neighbors_count.idxmax()} ({int(neighbors_count.max())} neighbors)")
print(f"Average neighbors per country: {neighbors_count.mean():.2f}")