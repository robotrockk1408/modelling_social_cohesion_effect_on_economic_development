import libpysal as lps
from esda.moran import Moran
from spreg import OLS
import numpy as np
import pandas as pd
from libpysal.weights import W

# Import data
df_gdp=pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\eu_log_gdp_per_cap_ppp.csv')
df_pca=pd.read_csv(r'D:\SC_GRP\git_clone\data\pca_components.csv')
W_df=pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\spatial_weights_row_standardized.csv', index_col=0)

# Filter for 2020 year
df_gdp_2020 = df_gdp[df_gdp['Year'] == 2020].copy()
df_pca_2020 = df_pca[df_pca['Year'] == 2020].copy()

# Convert all values to float
W_df = W_df.astype(float)

# Prepare spatial matrix for the test

W_array = W_df.values

# Convert to libpysal W format
# Create neighbors dictionary
n = W_array.shape[0]
neighbors = {}
weights = {}

for i in range(n):
    # Find neighbors (non-zero entries)
    neighbor_indices = np.where(W_array[i, :] > 0)[0].tolist()
    neighbor_weights = W_array[i, neighbor_indices].tolist()

    neighbors[i] = neighbor_indices
    weights[i] = neighbor_weights

# Create W object
w = W(neighbors, weights)

print(f"Spatial weights object created: {w.n} observations")
print(f"Average number of neighbors: {w.mean_neighbors:.2f}")

# Prepare your data
y = df_gdp_2020['LOG_GDP_PER_CAP'].values  # e.g., social cohesion index
X = df_pca_2020[['PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8']].values  # Your independent variables (PCA components)

print(y)
print(X)

# Convert W to libpysal format
# from libpysal.weights import W as libW
# w = libW.from_dataframe(W_df)  # or use your saved matrix
#
# # Test 1: Moran's I on dependent variable
# moran = Moran(y, w)
# print("=== Moran's I Test (Dependent Variable) ===")
# print(f"Moran's I: {moran.I:.4f}")
# print(f"Expected I: {moran.EI:.4f}")
# print(f"p-value: {moran.p_sim:.4f}")
# print(f"Interpretation: {'Significant spatial autocorrelation' if moran.p_sim < 0.05 else 'No spatial autocorrelation'}")
#
# # Test 2: Moran's I on OLS residuals
# ols = OLS(y, X, w=w, name_y='y', name_x=['x1', 'x2'])
# residuals = ols.u
# moran_resid = Moran(residuals.flatten(), w)
# print("\n=== Moran's I Test (OLS Residuals) ===")
# print(f"Moran's I: {moran_resid.I:.4f}")
# print(f"p-value: {moran_resid.p_sim:.4f}")