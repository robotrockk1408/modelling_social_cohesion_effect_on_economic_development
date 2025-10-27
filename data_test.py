import libpysal as lps
from esda.moran import Moran
from spreg import OLS
import numpy as np
import pandas as pd
from libpysal.weights import W

# Import data
df_gdp = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\eu_log_gdp_per_cap_ppp.csv')
df_pca = pd.read_csv(r'D:\SC_GRP\git_clone\data\pca_components.csv')
W_df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\spatial_weights_row_standardized.csv', index_col=0)

# Rename "Country Name" to "Country" in df_gdp
df_gdp = df_gdp.rename(columns={'Country Name': 'Country'})

# Filter for 2020 year
df_gdp_2020 = df_gdp[df_gdp['Year'] == 2020].copy()
df_pca_2020 = df_pca[df_pca['Year'] == 2020].copy()

# Merge GDP and PCA data
df_2020 = df_gdp_2020.merge(df_pca_2020, on=['Country', 'Year'], how='inner')

# CRITICAL: Ensure country order matches W matrix
df_2020 = df_2020.set_index('Country').reindex(W_df.index).reset_index(names='Country')

# *** MOVE THIS EARLIER: Convert W_df to array BEFORE cleaning data ***
W_df = W_df.astype(float)
W_array = W_df.values

# Now continue with data cleaning
print("=== DATA CHECK (Before cleaning) ===")
print(f"Data shape: {df_2020.shape}")
print(f"Missing values:\n{df_2020[['LOG_GDP_PER_CAP', 'PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8']].isnull().sum()}")

# Identify countries with missing data
missing_countries = df_2020[df_2020[['LOG_GDP_PER_CAP', 'PC1']].isnull().any(axis=1)]['Country'].tolist()
print(f"\nCountries with missing data: {missing_countries}")

# Drop rows with missing values
df_2020_clean = df_2020.dropna(subset=['LOG_GDP_PER_CAP', 'PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8'])

print(f"\n=== DATA CHECK (After cleaning) ===")
print(f"Countries remaining: {len(df_2020_clean)}")
print(f"Countries removed: {len(df_2020) - len(df_2020_clean)}")
print(f"Data shape: {df_2020_clean.shape}")

# Adjust W matrix to match cleaned data
remaining_countries = df_2020_clean['Country'].tolist()
remaining_indices = [i for i, country in enumerate(W_df.index) if country in remaining_countries]

print(f"\nCountries in analysis: {remaining_countries}")

# Subset the W matrix to only include remaining countries
W_array_clean = W_array[np.ix_(remaining_indices, remaining_indices)]

# Recreate W object with adjusted matrix
n = W_array_clean.shape[0]
neighbors = {}
weights = {}

for i in range(n):
    neighbor_indices = np.where(W_array_clean[i, :] > 0)[0].tolist()
    neighbor_weights = W_array_clean[i, neighbor_indices].tolist()
    neighbors[i] = neighbor_indices
    weights[i] = neighbor_weights

# Create adjusted W object
w = W(neighbors, weights)

print(f"\n=== SPATIAL WEIGHTS (Adjusted) ===")
print(f"Spatial weights object created: {w.n} observations")
print(f"Average number of neighbors: {w.mean_neighbors:.2f}")

# Prepare your data from cleaned dataframe
y = df_2020_clean['LOG_GDP_PER_CAP'].values
X = df_2020_clean[['PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8']].values

# Verify dimensions
print(f"\n=== DIMENSIONS CHECK ===")
print(f"y shape: {y.shape}")
print(f"X shape: {X.shape}")
print(f"W shape: {W_array_clean.shape}")
assert y.shape[0] == w.n, f"Dimension mismatch: y has {y.shape[0]} obs, W has {w.n}"
assert X.shape[0] == w.n, f"Dimension mismatch: X has {X.shape[0]} obs, W has {w.n}"

# Check for any remaining NaN values
print(f"\nAny NaN in y: {np.isnan(y).any()}")
print(f"Any NaN in X: {np.isnan(X).any()}")

# Test 1: Moran's I on dependent variable (LOG_GDP_PER_CAP)
print("\n" + "="*60)
print("=== Moran's I Test (Dependent Variable: LOG_GDP_PER_CAP) ===")
print("="*60)
moran = Moran(y, w)
print(f"Moran's I: {moran.I:.4f}")
print(f"Expected I: {moran.EI:.4f}")
print(f"Z-score: {moran.z_sim:.4f}")
print(f"p-value: {moran.p_sim:.4f}")
if moran.p_sim < 0.05:
    print(f"✓ SIGNIFICANT spatial autocorrelation detected")
    print(f"  → Countries with similar GDP tend to cluster together")
else:
    print(f"✗ No significant spatial autocorrelation")
    print(f"  → GDP distribution appears random across space")

# Test 2: Moran's I on OLS residuals
print("\n" + "="*60)
print("=== Moran's I Test (OLS Residuals) ===")
print("="*60)

# Run OLS regression
pc_names = ['PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8']
ols = OLS(y.reshape(-1, 1), X, w=w,
          name_y='LOG_GDP_PER_CAP',
          name_x=pc_names,
          name_ds='EU Countries 2020')

print("\nOLS Model Summary:")
print(f"R-squared: {ols.r2:.4f}")
print(f"Adjusted R-squared: {ols.ar2:.4f}")
print(f"F-statistic p-value: {ols.f_stat[1]:.4f}")

# Test residuals for spatial autocorrelation
residuals = ols.u
moran_resid = Moran(residuals.flatten(), w)

print(f"\nMoran's I (Residuals): {moran_resid.I:.4f}")
print(f"Expected I: {moran_resid.EI:.4f}")
print(f"Z-score: {moran_resid.z_sim:.4f}")
print(f"p-value: {moran_resid.p_sim:.4f}")

if moran_resid.p_sim < 0.05:
    print(f"\n⚠️ SIGNIFICANT spatial autocorrelation in residuals!")
    print(f"   → OLS model is INADEQUATE")
    print(f"   → MUST use Spatial Autoregressive (SAR) model")
else:
    print(f"\n✓ No significant spatial autocorrelation in residuals")
    print(f"  → OLS model is adequate")
    print(f"  → Spatial model not necessary (but can still be used)")

# Test 3: Moran's I on each principal component (bonus check)
print("\n" + "="*60)
print("=== Moran's I for Each Principal Component ===")
print("="*60)
for i, pc in enumerate(pc_names):
    pc_values = df_2020_clean [pc].values
    moran_pc = Moran(pc_values, w)
    sig_marker = "***" if moran_pc.p_sim < 0.01 else "**" if moran_pc.p_sim < 0.05 else "*" if moran_pc.p_sim < 0.1 else ""
    print(f"{pc}: I={moran_pc.I:6.3f}, p={moran_pc.p_sim:.4f} {sig_marker}")

print("\n*** p<0.01, ** p<0.05, * p<0.1")

# Final recommendation
print("\n" + "="*60)
print("=== RECOMMENDATION ===")
print("="*60)
if moran_resid.p_sim < 0.05:
    print("✓ Proceed with SAR model (Spatial Lag or Spatial Error)")
    print("  Run Lagrange Multiplier tests to determine which type")
else:
    print("→ OLS is statistically adequate, but consider SAR for:")
    print("  - Theoretical reasons (spatial spillovers expected)")
    print("  - Improved model fit (check AIC/BIC)")