import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Налаштування стилю графіків
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

DATA_DIR = "data/analysis_ch_3"
INPUT_FILE = os.path.join(DATA_DIR, "master_spatial_cluster_dataset_mesolevel_3_2.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "pca_weighted_coordinates_dataset_3_2.csv")

# ==========================================
# 1. ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА ПАНЕЛІ
# ==========================================
print("Завантаження даних та формування просторово-часової панелі...")
df = pd.read_csv(INPUT_FILE)

# Екстракція даних t0 (2021)
df_2021 = df[['Регіон', 'coop_2021', 'tol_2021', 'vol_per_10k_emp_2021', 'crime_2021',
              'inv_per_emp_2021', 'prof_per_emp_2021', 'inno_per_10k_emp_2020']].copy()
df_2021.columns = ['Регіон', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']
df_2021['Year'] = 2021

# Екстракція даних t1 (2024)
df_2024 = df[['Регіон', 'coop_2024', 'tol_2024', 'vol_per_10k_emp_2024', 'crime_2024',
              'inv_per_emp_2024', 'prof_per_emp_2024', 'inno_per_10k_emp_2024']].copy()
df_2024.columns = ['Регіон', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']
df_2024['Year'] = 2024

# Консолідація панелі
panel_df = pd.concat([df_2021, df_2024], ignore_index=True)
panel_df = panel_df.dropna().copy()

# Інверсія негативного стимулятора (злочинність)
panel_df['crime_inv'] = panel_df['crime'].max() - panel_df['crime']

X_vars = ['coop', 'tol', 'vol', 'crime_inv']
Y_vars = ['inv', 'prof', 'inno']

# ==========================================
# 2. СТАНДАРТИЗАЦІЯ ТА ЗВАЖЕНИЙ PCA
# ==========================================
print("Розрахунок зважених індексів PCA (Variance-Weighted PC Index)...")

scaler_X = StandardScaler()
scaler_Y = StandardScaler()

scaled_X = scaler_X.fit_transform(panel_df[X_vars])
scaled_Y = scaler_Y.fit_transform(panel_df[Y_vars])

# Ініціалізація PCA (виділяємо 2 компоненти для зважування)
pca_X = PCA(n_components=2)
pca_Y = PCA(n_components=2)

pca_result_X = pca_X.fit_transform(scaled_X)
pca_result_Y = pca_Y.fit_transform(scaled_Y)

# Екстракція часток поясненої дисперсії (ваг)
var_X1, var_X2 = pca_X.explained_variance_ratio_
var_Y1, var_Y2 = pca_Y.explained_variance_ratio_

print(f"\nІнформативність Вісі X: PC1 = {var_X1*100:.1f}%, PC2 = {var_X2*100:.1f}% (Разом: {(var_X1+var_X2)*100:.1f}%)")
print(f"Інформативність Вісі Y: PC1 = {var_Y1*100:.1f}%, PC2 = {var_Y2*100:.1f}% (Разом: {(var_Y1+var_Y2)*100:.1f}%)\n")

# Розрахунок зважених індексів
weight_X1 = var_X1 / (var_X1 + var_X2)
weight_X2 = var_X2 / (var_X1 + var_X2)
panel_df['Index_X_Cohesion_Raw'] = (weight_X1 * pca_result_X[:, 0]) + (weight_X2 * pca_result_X[:, 1])

weight_Y1 = var_Y1 / (var_Y1 + var_Y2)
weight_Y2 = var_Y2 / (var_Y1 + var_Y2)
panel_df['Index_Y_Resilience_Raw'] = (weight_Y1 * pca_result_Y[:, 0]) + (weight_Y2 * pca_result_Y[:, 1])

# Масштабування Min-Max [0, 10] для зручності інтерпретації фазового простору
def min_max_scale_10(series):
    return 10 * (series - series.min()) / (series.max() - series.min())

panel_df['Index_X_Cohesion'] = min_max_scale_10(panel_df['Index_X_Cohesion_Raw'])
panel_df['Index_Y_Resilience'] = min_max_scale_10(panel_df['Index_Y_Resilience_Raw'])

# ==========================================
# 3. РЕФОРМАТУВАННЯ ТА ЕКСПОРТ РЕЗУЛЬТАТІВ
# ==========================================
print("Експорт фінальних зважених координат...")

df_final = pd.DataFrame({'Регіон': df['Регіон'].dropna().unique()})

indices_2021 = panel_df[panel_df['Year'] == 2021][['Регіон', 'Index_X_Cohesion', 'Index_Y_Resilience']]
indices_2021.columns = ['Регіон', 'X_Cohesion_2021', 'Y_Resilience_2021']
df_final = df_final.merge(indices_2021, on='Регіон', how='left')

indices_2024 = panel_df[panel_df['Year'] == 2024][['Регіон', 'Index_X_Cohesion', 'Index_Y_Resilience']]
indices_2024.columns = ['Регіон', 'X_Cohesion_2024', 'Y_Resilience_2024']
df_final = df_final.merge(indices_2024, on='Регіон', how='left')

df_final.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
print(f"Матрицю зважених координат експортовано до: {OUTPUT_FILE}")