import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "=" * 60)
print("--- ЕТАП: КОМПЛЕКСНИЙ АНАЛІЗ КОНВЕРГЕНЦІЇ (ALL FACTORS) ---")
print("=" * 60)

# 1. Завантаження
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')
except FileNotFoundError:
    print("❌ Спочатку виконайте скрипт генерації фінального датасету.")
    exit()

# 2. Параметри конвергенції
start_year = 2017
end_year = 2022
col_start = f'GDP_PPP_{start_year}'
col_end = f'GDP_PPP_{end_year}'

# Список факторів для тестування
factors_to_test = [
    'Participation',  # Двигун (Action)
    'Connectedness',  # Мастило (Trust)
    'Bridging',  # Відкритість (Tolerance)
    'Civic',  # Дотримання норм (Законослухняність)
    'Connectedness_std'  # Гальмо (Polarization)
]

# Фільтрація і підготовка
# Переконуємось, що всі колонки є
available_factors = [f for f in factors_to_test if f in df.columns]
cols_needed = ['Country', 'WB_Name', col_start, col_end] + available_factors

df_conv = df[cols_needed].dropna()

# Розрахунок росту (CAGR або Log Diff)
# Log Difference: ln(Y_end) - ln(Y_start) approx growth rate over period
# Ділимо на кількість років, щоб отримати Average Annual Growth
df_conv['Growth'] = (np.log(df_conv[col_end]) - np.log(df_conv[col_start])) / (end_year - start_year)
df_conv['ln_Initial_GDP'] = np.log(df_conv[col_start])

print(f"Аналіз росту за {start_year}-{end_year}. Країн у вибірці: {len(df_conv)}")

# 3. ЦИКЛ МОДЕЛЮВАННЯ
results = []

# --- Базова Модель (Base) ---
mod_base = smf.ols('Growth ~ ln_Initial_GDP', data=df_conv).fit()
results.append({
    'Model': 'Base (Econ Only)',
    'Beta (Speed)': mod_base.params['ln_Initial_GDP'],
    'P_Beta': mod_base.pvalues['ln_Initial_GDP'],
    'Factor': '-',
    'Coef_Factor': np.nan,
    'P_Factor': np.nan,
    'Adj_R2': mod_base.rsquared_adj
})

# --- Тестування кожного фактору окремо ---
for fac in available_factors:
    formula = f'Growth ~ ln_Initial_GDP + {fac}'
    model = smf.ols(formula, data=df_conv).fit()

    results.append({
        'Model': f'+ {fac}',
        'Beta (Speed)': model.params['ln_Initial_GDP'],
        'P_Beta': model.pvalues['ln_Initial_GDP'],
        'Factor': fac,
        'Coef_Factor': model.params[fac],
        'P_Factor': model.pvalues[fac],
        'Adj_R2': model.rsquared_adj
    })

# 4. ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ
res_df = pd.DataFrame(results).round(4)


# Додаємо "зірочки" значущості
def stars(p):
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.1: return '*'
    return ''


res_df['Sig_Factor'] = res_df['P_Factor'].apply(lambda x: stars(x) if pd.notna(x) else '')
res_df['Sig_Beta'] = res_df['P_Beta'].apply(stars)

# Сортуємо за якістю моделі (R2)
res_df = res_df.sort_values(by='Adj_R2', ascending=False)

print("\n" + "-" * 80)
print(f"РЕЗУЛЬТАТИ ТЕСТУВАННЯ МЕХАНІЗМІВ КОНВЕРГЕНЦІЇ")
print("-" * 80)
# Виводимо красиву таблицю
cols_show = ['Model', 'Beta (Speed)', 'Sig_Beta', 'Coef_Factor', 'Sig_Factor', 'Adj_R2']
print(res_df[cols_show].to_string(index=False))

print("\n--- ІНТЕРПРЕТАЦІЯ ---")
best_model = res_df.iloc[0]
print(f"🏆 Найкраща модель: {best_model['Model']} (R2 = {best_model['Adj_R2']:.3f})")

if best_model['Factor'] == 'Connectedness_std':
    print("🚨 Увага! Найсильніший вплив має ПОЛЯРИЗАЦІЯ (негативний).")
    print("Це підтверджує гіпотезу про 'латентну фазу': розкол блокує ріст.")
elif best_model['Factor'] == 'Participation':
    print("🚀 Активність є головним драйвером росту.")
elif best_model['Factor'] == 'Connectedness':
    print("🏛️ Довіра до інституцій є ключем до конвергенції.")

# 5. ГРАФІК (Порівняння R2)
plt.figure(figsize=(10, 5))
sns.barplot(x='Adj_R2', y='Model', data=res_df, palette='viridis')
plt.title(f'Explanatory Power of Convergence Models (Adj. R2)\nPeriod: {start_year}-{end_year}')
plt.axvline(x=res_df[res_df['Model'] == 'Base (Econ Only)']['Adj_R2'].values[0], color='red', linestyle='--',
            label='Base Level')
plt.legend()
plt.tight_layout()
plt.show()