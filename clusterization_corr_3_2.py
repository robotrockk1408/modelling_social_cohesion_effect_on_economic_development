import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Налаштування академічного стилю візуалізації
sns.set_theme(style="white")
plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif'})

DATA_DIR = "data/analysis_ch_3"
INPUT_FILE = os.path.join(DATA_DIR, "master_spatial_cluster_dataset_mesolevel_3_2.csv")

# ==========================================
# 1. ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА ДАНИХ
# ==========================================
print("Завантаження даних для кореляційного аналізу...")
df = pd.read_csv(INPUT_FILE)

# Інверсія злочинності для коректного напрямку (більше = краще)
# Використовуємо загальний максимум за обидва роки для збереження масштабу
max_crime = max(df['crime_2021'].max(), df['crime_2024'].max())
df['crime_inv_2021'] = max_crime - df['crime_2021']
df['crime_inv_2024'] = max_crime - df['crime_2024']

# Визначаємо списки змінних для 2021 (t0) та 2024 (t1)
vars_X_2021 = ['coop_2021', 'tol_2021', 'vol_per_10k_emp_2021', 'crime_inv_2021']
vars_X_2024 = ['coop_2024', 'tol_2024', 'vol_per_10k_emp_2024', 'crime_inv_2024']

vars_Y_2021 = ['inv_per_emp_2021', 'prof_per_emp_2021', 'inno_per_10k_emp_2020'] # 2020 як база
vars_Y_2024 = ['inv_per_emp_2024', 'prof_per_emp_2024', 'inno_per_10k_emp_2024']

# Короткі назви для графіків
labels_X = ['Співпраця (Coop)', 'Толерантність (Tol)', 'Волонтерство (Vol)', 'Безпека (Crime_Inv)']
labels_Y = ['Інвестиції (Inv)', 'Прибуток (Prof)', 'Інновації (Inno)']

# ==========================================
# 2. РОЗРАХУНОК МАТРИЦЬ (Пірсон)
# ==========================================
# Розраховуємо кореляції (pandas автоматично ігнорує NaN через pairwise deletion)
corr_X_2021 = df[vars_X_2021].corr()
corr_X_2024 = df[vars_X_2024].corr()

corr_Y_2021 = df[vars_Y_2021].corr()
corr_Y_2024 = df[vars_Y_2024].corr()

# ==========================================
# 3. ВІЗУАЛІЗАЦІЯ ВІСІ X (ЗГУРТОВАНІСТЬ)
# ==========================================
print("Генерація кореляційних матриць для Вісі X...")
fig_x, axes_x = plt.subplots(1, 2, figsize=(14, 6))
fig_x.suptitle('Трансформація структури соціально-інституційної згуртованості (Вісь X)', fontsize=14, fontweight='bold')

# Налаштування кольорової шкали (від синього -1 до червоного +1)
cmap = sns.diverging_palette(230, 20, as_cmap=True)

# Графік 2021
sns.heatmap(corr_X_2021, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1,
            xticklabels=labels_X, yticklabels=labels_X, square=True, linewidths=.5, ax=axes_x[0], cbar=False)
axes_x[0].set_title('Довоєнний період ($t_0$: 2021)', fontsize=12)

# Графік 2024
sns.heatmap(corr_X_2024, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1,
            xticklabels=labels_X, yticklabels=labels_X, square=True, linewidths=.5, ax=axes_x[1])
axes_x[1].set_title('Умови воєнного шоку ($t_1$: 2024)', fontsize=12)

plt.tight_layout()
out_x = os.path.join(DATA_DIR, "correlation_matrix_X_cohesion.png")
plt.savefig(out_x, dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# 4. ВІЗУАЛІЗАЦІЯ ВІСІ Y (ЕКОНОМІЧНА СТІЙКІСТЬ)
# ==========================================
print("Генерація кореляційних матриць для Вісі Y...")
fig_y, axes_y = plt.subplots(1, 2, figsize=(14, 6))
fig_y.suptitle('Трансформація структури економічної стійкості (Вісь Y)', fontsize=14, fontweight='bold')

# Графік 2021
sns.heatmap(corr_Y_2021, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1,
            xticklabels=labels_Y, yticklabels=labels_Y, square=True, linewidths=.5, ax=axes_y[0], cbar=False)
axes_y[0].set_title('Довоєнний період ($t_0$: 2021)', fontsize=12)

# Графік 2024
sns.heatmap(corr_Y_2024, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1,
            xticklabels=labels_Y, yticklabels=labels_Y, square=True, linewidths=.5, ax=axes_y[1])
axes_y[1].set_title('Умови воєнного шоку ($t_1$: 2024)', fontsize=12)

plt.tight_layout()
out_y = os.path.join(DATA_DIR, "correlation_matrix_Y_resilience.png")
plt.savefig(out_y, dpi=300, bbox_inches='tight')
plt.close()

print(f"Матриці успішно збережено у директорію:\n1. {out_x}\n2. {out_y}")