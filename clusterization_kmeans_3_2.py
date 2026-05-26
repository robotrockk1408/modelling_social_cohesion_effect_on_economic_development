import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.patches as mpatches

# Налаштування стилю для дисертації
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif'})

DATA_DIR = "data/analysis_ch_3"
MASTER_FILE = os.path.join(DATA_DIR, "master_spatial_cluster_dataset_mesolevel_3_2.csv")
PCA_FILE = os.path.join(DATA_DIR, "pca_weighted_coordinates_dataset_3_2.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "final_cluster_migration_results.csv")

# ==========================================
# 1. ІНТЕГРАЦІЯ ДАНИХ ТА ПІДГОТОВКА ПАНЕЛІ
# ==========================================
print("Консолідація даних для багатовимірної кластеризації...")
df_master = pd.read_csv(MASTER_FILE)
df_pca = pd.read_csv(PCA_FILE)

# Об'єднуємо мастер-дані з координатами PCA
df = df_master.merge(df_pca, on='Регіон', how='inner')

# Інверсія злочинності
max_crime = max(df['crime_2021'].max(), df['crime_2024'].max())
df['crime_inv_2021'] = max_crime - df['crime_2021']
df['crime_inv_2024'] = max_crime - df['crime_2024']

# Змінні для K-Means (7 оригінальних метрик)
vars_2021 = ['coop_2021', 'tol_2021', 'vol_per_10k_emp_2021', 'crime_inv_2021', 'inv_per_emp_2021', 'prof_per_emp_2021',
             'inno_per_10k_emp_2020']
vars_2024 = ['coop_2024', 'tol_2024', 'vol_per_10k_emp_2024', 'crime_inv_2024', 'inv_per_emp_2024', 'prof_per_emp_2024',
             'inno_per_10k_emp_2024']

# Формування єдиної панелі (Pooled Data) для фіксації центроїдів
df_21 = df[['Регіон', 'X_Cohesion_2021', 'Y_Resilience_2021'] + vars_2021].copy()
df_21.columns = ['Регіон', 'PCA_X', 'PCA_Y', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']
df_21['Year'] = 2021

df_24 = df[['Регіон', 'X_Cohesion_2024', 'Y_Resilience_2024'] + vars_2024].copy()
df_24.columns = ['Регіон', 'PCA_X', 'PCA_Y', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']
df_24['Year'] = 2024

panel_df = pd.concat([df_21, df_24], ignore_index=True).dropna().copy()

# ==========================================
# 2. АЛГОРИТМ K-MEANS
# ==========================================
print("Виконання алгоритму K-Means у 7-вимірному просторі...")
features = ['coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']

# Стандартизація даних перед розрахунком евклідової відстані
scaler = StandardScaler()
scaled_features = scaler.fit_transform(panel_df[features])

# Запуск алгоритму (k=4 квадранти, random_state для відтворюваності в дисертації)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
panel_df['Cluster_ID'] = kmeans.fit_predict(scaled_features)

# ==========================================
# 3. ЕВРИСТИЧНЕ ПРИЗНАЧЕННЯ НАЗВ КЛАСТЕРАМ
# ==========================================
# Аналізуємо положення центроїдів кластерів у фазовому просторі PCA для їх класифікації
cluster_centers = panel_df.groupby('Cluster_ID')[['PCA_X', 'PCA_Y']].mean()
median_x = panel_df['PCA_X'].median()
median_y = panel_df['PCA_Y'].median()

cluster_names = {}
cluster_colors = {}
for cluster_id, row in cluster_centers.iterrows():
    if row['PCA_X'] >= median_x and row['PCA_Y'] >= median_y:
        cluster_names[cluster_id] = "Системна стійкість (High-High)"
        cluster_colors[cluster_id] = "#2ecc71"  # Зелений
    elif row['PCA_X'] < median_x and row['PCA_Y'] >= median_y:
        cluster_names[cluster_id] = "Економічний прагматизм (Low-High)"
        cluster_colors[cluster_id] = "#3498db"  # Синій
    elif row['PCA_X'] >= median_x and row['PCA_Y'] < median_y:
        cluster_names[cluster_id] = "Гуманітарна мобілізація (High-Low)"
        cluster_colors[cluster_id] = "#f39c12"  # Помаранчевий
    else:
        cluster_names[cluster_id] = "Пастка виживання (Low-Low)"
        cluster_colors[cluster_id] = "#e74c3c"  # Червоний

panel_df['Cluster_Name'] = panel_df['Cluster_ID'].map(cluster_names)
panel_df['Color'] = panel_df['Cluster_ID'].map(cluster_colors)

# ==========================================
# 4. ВІЗУАЛІЗАЦІЯ ФАЗОВИХ ПЕРЕХОДІВ (MIGRATION MAP)
# ==========================================
print("Генерація карти фазових переходів...")
plt.figure(figsize=(14, 10))

# Малюємо квадранти
plt.axvline(x=median_x, color='gray', linestyle='--', alpha=0.5)
plt.axhline(y=median_y, color='gray', linestyle='--', alpha=0.5)

# Словник для зберігання легенди кольорів
legend_handles = []
added_labels = set()

# Малюємо вектори міграції для кожного регіону
regions = panel_df['Регіон'].unique()
for region in regions:
    reg_data = panel_df[panel_df['Регіон'] == region].sort_values('Year')

    if len(reg_data) == 2:  # Якщо є дані за обидва роки
        x_2021, y_2021 = reg_data.iloc[0]['PCA_X'], reg_data.iloc[0]['PCA_Y']
        x_2024, y_2024 = reg_data.iloc[1]['PCA_X'], reg_data.iloc[1]['PCA_Y']
        color_2024 = reg_data.iloc[1]['Color']
        cluster_name_24 = reg_data.iloc[1]['Cluster_Name']

        # Точка 2021 (Стартова, прозора)
        plt.scatter(x_2021, y_2021, color='lightgray', s=80, edgecolors='gray', zorder=2)

        # Стрілка міграції
        plt.annotate('', xy=(x_2024, y_2024), xytext=(x_2021, y_2021),
                     arrowprops=dict(arrowstyle="->", color=color_2024, lw=1.5, alpha=0.7), zorder=1)

        # Точка 2024 (Фінішна)
        plt.scatter(x_2024, y_2024, color=color_2024, s=120, edgecolors='black', zorder=3)

        # Підпис регіону біля точки 2024
        plt.text(x_2024 + 0.1, y_2024 + 0.1, region, fontsize=9, alpha=0.8, fontweight='bold')

        # Формування легенди
        if cluster_name_24 not in added_labels:
            legend_handles.append(mpatches.Patch(color=color_2024, label=cluster_name_24))
            added_labels.add(cluster_name_24)

# Додаємо елемент легенди для стартової точки
legend_handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgray',
                                 markeredgecolor='gray', markersize=10, label='Стан у 2021 році ($t_0$)'))

plt.title('Фазові переходи регіонів України: Вплив війни на згуртованість та стійкість (2021 \u2192 2024)',
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Вісь X: Зважений індекс соціально-інституційної згуртованості (0-10)', fontsize=12)
plt.ylabel('Вісь Y: Зважений індекс економічної стійкості (0-10)', fontsize=12)
plt.legend(handles=legend_handles, loc='best', frameon=True, fontsize=10)
plt.grid(alpha=0.3)

# Збереження графіку
plt.tight_layout()
plot_path = os.path.join(DATA_DIR, "cluster_phase_transition_map.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# 5. ЕКСПОРТ РЕЗУЛЬТАТІВ КЛАСТЕРИЗАЦІЇ
# ==========================================
# Формуємо зручну таблицю: Регіон | Кластер 2021 | Кластер 2024 | Зміна?
res_2021 = panel_df[panel_df['Year'] == 2021][['Регіон', 'Cluster_Name']].rename(columns={'Cluster_Name': 'Клас_2021'})
res_2024 = panel_df[panel_df['Year'] == 2024][['Регіон', 'Cluster_Name']].rename(columns={'Cluster_Name': 'Клас_2024'})

df_transitions = res_2021.merge(res_2024, on='Регіон', how='outer')
df_transitions['Фазовий_перехід'] = np.where(df_transitions['Клас_2021'] == df_transitions['Клас_2024'],
                                             'Стабільний', 'Міграція')

df_transitions.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
print(f"Таблицю фазових переходів експортовано до: {OUTPUT_FILE}")