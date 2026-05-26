import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Налаштування академічного стилю
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

DATA_DIR = "data/analysis_ch_3"
MASTER_FILE = os.path.join(DATA_DIR, "master_spatial_cluster_dataset_mesolevel_3_2.csv")

# ==========================================
# 1. ПІДГОТОВКА ПАНЕЛІ ДАНИХ
# ==========================================
print("Завантаження даних для оцінки кластерної структури...")
df = pd.read_csv(MASTER_FILE)

# Інверсія злочинності
max_crime = max(df['crime_2021'].max(), df['crime_2024'].max())
df['crime_inv_2021'] = max_crime - df['crime_2021']
df['crime_inv_2024'] = max_crime - df['crime_2024']

# Формування панелі
vars_2021 = ['coop_2021', 'tol_2021', 'vol_per_10k_emp_2021', 'crime_inv_2021', 'inv_per_emp_2021', 'prof_per_emp_2021', 'inno_per_10k_emp_2020']
vars_2024 = ['coop_2024', 'tol_2024', 'vol_per_10k_emp_2024', 'crime_inv_2024', 'inv_per_emp_2024', 'prof_per_emp_2024', 'inno_per_10k_emp_2024']

df_21 = df[['Регіон'] + vars_2021].copy()
df_21.columns = ['Регіон', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']

df_24 = df[['Регіон'] + vars_2024].copy()
df_24.columns = ['Регіон', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']

panel_df = pd.concat([df_21, df_24], ignore_index=True).dropna()

# ==========================================
# 2. РОЗРАХУНОК МЕТРИК ДЛЯ K = 1..10
# ==========================================
print("Стандартизація та розрахунок критерію WCSS...")
features = ['coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']
X = StandardScaler().fit_transform(panel_df[features])

wcss = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# ==========================================
# 3. ВІЗУАЛІЗАЦІЯ (ТІЛЬКИ ЛІКОТЬ)
# ==========================================
print("Генерація діаграми...")
fig, ax = plt.subplots(figsize=(10, 6))

color = 'darkred'
ax.plot(K_range, wcss, marker='o', linestyle='-', color=color, linewidth=2.5, markersize=8)

# Додаємо лінію-маркер для k=4, щоб акцентувати увагу
ax.axvline(x=4, color='gray', linestyle='--', alpha=0.7)
ax.text(4.2, max(wcss)*0.8, 'Оптимальний\nвибір (k=4)', fontsize=11, color='black',
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.5'))

ax.set_xlabel('Кількість кластерів (k)', fontsize=12, fontweight='bold')
ax.set_ylabel('Внутрішньокластерна сума квадратів (WCSS)', fontsize=12, fontweight='bold')
ax.set_xticks(K_range)
ax.grid(alpha=0.4)

plt.title('Оптимізація кількості кластерів (Метод ліктя)\nдля моделювання фазових переходів регіонів',
          fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()

# Збереження
plot_path = os.path.join(DATA_DIR, "kmeans_elbow_only.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"Графік оптимізації збережено до: {plot_path}")
plt.show()