import libpysal as lps
from esda.moran import Moran
from spreg import OLS
import numpy as np

# Import data
df_gdp=pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\eu_log_gdp_per_cap_ppp.csv')
df_pca=pd.read_csv(r'D:\SC_GRP\git_clone\data\pca_components.csv')

# Prepare your data
y = df['dependent_variable'].values  # e.g., social cohesion index
X = df[['PC1', 'PC2', 'PC3', ...]].values  # Your independent variables (PCA components)

# Convert W to libpysal format
from libpysal.weights import W as libW
w = libW.from_dataframe(W_df)  # or use your saved matrix

# Test 1: Moran's I on dependent variable
moran = Moran(y, w)
print("=== Moran's I Test (Dependent Variable) ===")
print(f"Moran's I: {moran.I:.4f}")
print(f"Expected I: {moran.EI:.4f}")
print(f"p-value: {moran.p_sim:.4f}")
print(f"Interpretation: {'Significant spatial autocorrelation' if moran.p_sim < 0.05 else 'No spatial autocorrelation'}")

# Test 2: Moran's I on OLS residuals
ols = OLS(y, X, w=w, name_y='y', name_x=['x1', 'x2'])
residuals = ols.u
moran_resid = Moran(residuals.flatten(), w)
print("\n=== Moran's I Test (OLS Residuals) ===")
print(f"Moran's I: {moran_resid.I:.4f}")
print(f"p-value: {moran_resid.p_sim:.4f}")