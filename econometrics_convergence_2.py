import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "="*60)
print("--- ЕТАП: ECONOMICS vs SOCIOLOGY (CONVERGENCE BATTLE) ---")
print("="*60)

# 1. Завантаження
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')
except FileNotFoundError:
    print("❌ Спочатку виконайте скрипт генерації даних.")
    exit()

# 2. Підготовка даних (2017-2022)
start_year = 2017
end_year = 2022

# Формуємо колонки
col_gdp_start = f'GDP_PPP_{start_year}'
col_gdp_end = f'GDP_PPP_{end_year}'
col_inv = f'Capital_Form_{start_year}' # Інвестиції на початку періоду
col_edu = f'Edu_Exp_{start_year}'      # Освіта на початку періоду

# Фільтруємо
cols_needed = ['Country', col_gdp_start, col_gdp_end, col_inv, col_edu, 'Bridging', 'Connectedness_std']
df_battle = df[cols_needed].dropna()

# Трансформації
# Growth Rate
df_battle['Growth'] = (np.log(df_battle[col_gdp_end]) - np.log(df_battle[col_gdp_start])) / (end_year - start_year)
# Log Initial GDP
df_battle['ln_Initial'] = np.log(df_battle[col_gdp_start])
# Log Investment
df_battle['ln_Inv'] = np.log(df_battle[col_inv])
# Log Education
df_battle['ln_Edu'] = np.log(df_battle[col_edu])

print(f"Дані підготовлено. N={len(df_battle)}")

# 3. МОДЕЛЮВАННЯ

# --- Model 1: PURE SOCIAL (Наш фаворит Bridging) ---
mod_soc = smf.ols('Growth ~ ln_Initial + Bridging', data=df_battle).fit()

# --- Model 2: PURE ECON (Класика Солоу: Inv + Edu) ---
mod_econ = smf.ols('Growth ~ ln_Initial + ln_Inv + ln_Edu', data=df_battle).fit()

# --- Model 3: COMBINED (Хто кого?) ---
mod_comb = smf.ols('Growth ~ ln_Initial + ln_Inv + ln_Edu + Bridging', data=df_battle).fit()

# 4. ПОРІВНЯННЯ
results = [
    {
        "Model": "1. Social Only",
        "Vars": "Initial + Bridging",
        "Adj. R2": mod_soc.rsquared_adj,
        "AIC": mod_soc.aic,
        "Bridging P-val": mod_soc.pvalues['Bridging'],
        "Inv P-val": np.nan
    },
    {
        "Model": "2. Econ Only",
        "Vars": "Initial + Inv + Edu",
        "Adj. R2": mod_econ.rsquared_adj,
        "AIC": mod_econ.aic,
        "Bridging P-val": np.nan,
        "Inv P-val": mod_econ.pvalues['ln_Inv']
    },
    {
        "Model": "3. Combined",
        "Vars": "All Factors",
        "Adj. R2": mod_comb.rsquared_adj,
        "AIC": mod_comb.aic,
        "Bridging P-val": mod_comb.pvalues.get('Bridging', np.nan),
        "Inv P-val": mod_comb.pvalues.get('ln_Inv', np.nan)
    }
]

res_df = pd.DataFrame(results).round(4)

print("\n" + "-"*80)
print("РЕЗУЛЬТАТИ БИТВИ МОДЕЛЕЙ")
print("-" * 80)
print(res_df.to_string(index=False))

print("\n--- ДЕТАЛІ КОМБІНОВАНОЇ МОДЕЛІ ---")
print(mod_comb.summary().tables[1])

# 5. Аналіз "Переможця"
winner = res_df.loc[res_df['Adj. R2'].idxmax()]
print(f"\n🏆 Переможець за силою пояснення (R2): {winner['Model']}")

print("\n--- ЩО ЦЕ ОЗНАЧАЄ? ---")
if mod_comb.pvalues['Bridging'] < 0.1:
    print("✅ Bridging залишається значущим навіть при контролі інвестицій!")
    print("ВИСНОВОК: Згуртованість працює як ПРЯМИЙ фактор ефективності (TFP), а не просто стимулює інвестиції.")
else:
    print("⚠️ Bridging втратив значущість у присутності економіки.")
    print("ВИСНОВОК: Згуртованість працює ОПОСЕРЕДКОВАНО (через інвестиції).")
    print("Тобто: Високий Bridging -> Високі Інвестиції -> Високий Ріст.")