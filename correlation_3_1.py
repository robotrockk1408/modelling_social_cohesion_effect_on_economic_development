import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import os

# 1. Завантаження даних
file_path = "data/analysis_ch_3/CORRELATION_MASTER_PANEL_UKRAINE_3_1.csv"
df = pd.read_csv(file_path)

# Встановлюємо рік як індекс (зручно для графіків)
df = df.set_index('year')

# 2. Визначаємо групи змінних (Оновіть списки відповідно до ваших точних назв колонок)
# Група А: Згуртованість (Легатум)
cohesion_vars = [
    'legatum_family', 'legatum_networks', 'legatum_trust',
    'legatum_civic_part', 'legatum_tolerance'
]

# Група Б: Соціально-економічні показники (індекси, інвестиції, FSI тощо)
# Увага: перевірте, щоб ці назви точно збігалися з вашим CSV
econ_vars = [
    'fsi_score', 'fsi_c1_Security Apparatus', 'fsi_c2_Factionalized Elites', 'fsi_c3_Group Grievance',
    'cpi_score', 'ef_score', 'db_score',
    'hdi_score', 'egdi_score', 'epart_score',
    'democracy_score', 'gci_index', 'gci_inst', 'gci_lab_empl_coop', 'gci_ed', 'gci_lab_market',
    'gini_score', 'cap_inv_uneven', 'cap_inv_disp', 'cap_inv_p90_p10',
    'cap_inv_cv', 'cap_inv_hoover'  # Наші авторські метрики!
]

# Фільтруємо лише ті змінні, які реально є в датафреймі
cohesion_vars = [v for v in cohesion_vars if v in df.columns]
econ_vars = [v for v in econ_vars if v in df.columns]

# 3. Розрахунок кореляції та P-values
corr_matrix = pd.DataFrame(index=cohesion_vars, columns=econ_vars, dtype=float)
pval_matrix = pd.DataFrame(index=cohesion_vars, columns=econ_vars, dtype=float)

for c_var in cohesion_vars:
    for e_var in econ_vars:
        # Видаляємо NaN тільки для цієї пари, щоб не втратити зайві дані
        temp_df = df[[c_var, e_var]].dropna()
        if len(temp_df) > 5:  # Рахуємо лише якщо є більше 5 спільних років
            # Використовуємо Спірмена (рангова, стійка до викидів)
            rho, pval = spearmanr(temp_df[c_var], temp_df[e_var])
            corr_matrix.loc[c_var, e_var] = rho
            pval_matrix.loc[c_var, e_var] = pval

# Створюємо маску: приховуємо значення, якщо зв'язок статистично незначущий (p >= 0.05)
mask = pval_matrix >= 0.05

# 4. ВІЗУАЛІЗАЦІЯ 1: Кореляційна матриця (Heatmap)
plt.figure(figsize=(12, 6))
sns.heatmap(
    corr_matrix,
    mask=mask,  # Зафарбує незначущі клітинки
    annot=True,  # Покаже цифри
    fmt=".2f",  # Два знаки після коми
    cmap="coolwarm",  # Від синього (мінус) до червоного (плюс)
    vmin=-1, vmax=1,
    center=0,
    square=True,
    linewidths=.5,
    cbar_kws={"shrink": .8}
)
plt.title("Кореляційна матриця Спірмена: Згуртованість і Економіка (p < 0.05)", fontsize=14, pad=20)
plt.xlabel("Соціально-економічні показники")
plt.ylabel("Індикатори соціального капіталу (Legatum Institute)")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 5. Пошук найсильнішої пари для графіку динаміки
# Знаходимо індекси максимального за модулем значення в матриці (ігноруючи NaN/незначущі)
abs_corr = corr_matrix.abs()
if not abs_corr.isna().all().all():  # Якщо є хоча б одна значуща кореляція
    max_c_var, max_e_var = abs_corr.stack().idxmax()
    max_corr_val = corr_matrix.loc[max_c_var, max_e_var]

    print(f"\nНайсильніший зв'язок: {max_c_var} та {max_e_var} (r = {max_corr_val:.2f})")

    # 6. ВІЗУАЛІЗАЦІЯ 2: Графік динаміки (Twin Axes)
    plot_df = df[[max_c_var, max_e_var]].dropna()

    fig, ax1 = plt.subplots(figsize=(10, 5))

    color1 = 'tab:blue'
    ax1.set_xlabel('Рік', fontsize=12)
    ax1.set_ylabel(max_c_var, color=color1, fontsize=12)
    ax1.plot(plot_df.index, plot_df[max_c_var], color=color1, marker='o', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # Друга вісь Y для показника з іншою шкалою
    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.set_ylabel(max_e_var, color=color2, fontsize=12)
    ax2.plot(plot_df.index, plot_df[max_e_var], color=color2, marker='s', linewidth=2, linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color2)

    plt.title(f"Динаміка розвитку: {max_c_var} та {max_e_var}", fontsize=14, pad=15)
    fig.tight_layout()
    plt.show()
else:
    print("\nНе знайдено жодної статистично значущої кореляції (p < 0.05).")