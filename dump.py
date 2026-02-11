# import matplotlib.pyplot as plt
# import seaborn as sns
# import pandas as pd
# import numpy as np
#
# ### Крок 1. Фільтрація та обробка пропущених значень (Handling Missing Data)
# # 1. Завантаження (тільки потрібні колонки)
# # Q46-Q56 - це часто довіра, Q6-Q9 - сім'я тощо. Вставте свої коди.
# cols_to_keep = (['cntry_AN', 'year', 'in_study', 'A002', 'A165', 'A124_02', 'A124_06',
#                 'F118', 'G006', 'E069_06', 'E069_07', 'E069_12', 'E069_17', 'E069_11',
#                 'A004', 'E023', 'E025'])
# df = pd.read_csv(r'D:\SC_GRP\git_clone\data\raw\EVS_WVS_Joint_v5.0_filtered.csv',
#                  usecols=cols_to_keep,
#                  sep=';',
#                  encoding='latin-1')
#
# # 2. Фільтрація країн (ЄС + Україна)
# # target_countries = ['UA', 'DE', 'PL', 'FR', 'ES'] # Додайте всі коди
# # df = df[df['B_COUNTRY_ALPHA'].isin(target_countries)]
#
# # Фільтруємо за умовою in_study == 1
# df = df[df['in_study'] == 1]
#
# # 3. Обробка "сміттєвих" кодів WVS
# # У WVS негативні значення - це зазвичай missing values
# df[cols_to_keep] = df[cols_to_keep].replace([-1, -2, -3, -4, -5], np.nan)
#
# print(df.shape)
# # 4. Видалення рядків з великою кількістю пропусків
# # Якщо респондент не відповів на половину питань - він нам не потрібен
# df.dropna(thresh=len(cols_to_keep)*0.7, inplace=True)
#
# print(df.head())
# print(df.shape)

######### Centering as a Fix to Multicolinearity check
# import pandas as pd
# import numpy as np
# import statsmodels.formula.api as smf
# from statsmodels.stats.outliers_influence import variance_inflation_factor
#
# print("\n" + "=" * 80)
# print("--- ЕКСПЕРИМЕНТ: ЦЕНТРУВАННЯ ЗМІННИХ (CENTERING) ---")
# print("=" * 80)
#
# # 1. Завантаження даних (2019 Base)
# file_path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
# stable_year = 2019
#
# try:
#     df = pd.read_csv(file_path)
# except FileNotFoundError:
#     print("❌ Файл не знайдено.")
#     exit()
#
# # 2. Підготовка даних
# reg_data = []
# for idx, row in df.iterrows():
#     try:
#         Y = row[f'GDP_PPP_{stable_year}']
#         K = row[f'Capital_Form_{stable_year}']
#         L = row[f'Labor_Part_{stable_year}']
#         part = row['Participation']
#
#         if any(pd.isna([Y, K, L, part])) or any(v <= 0 for v in [Y, K, L]): continue
#
#         reg_data.append({
#             'ln_Y': np.log(Y),
#             'ln_K': np.log(K),
#             'ln_L': np.log(L),
#             'SC_Part': np.log(part)
#         })
#     except: continue
#
# df_reg = pd.DataFrame(reg_data)
#
# # 3. ЦЕНТРУВАННЯ ЗМІННИХ (Mean Centering)
# # Віднімаємо середнє від кожного предиктора
# df_reg['ln_K_cent'] = df_reg['ln_K'] - df_reg['ln_K'].mean()
# df_reg['ln_L_cent'] = df_reg['ln_L'] - df_reg['ln_L'].mean()
# df_reg['SC_Part_cent'] = df_reg['SC_Part'] - df_reg['SC_Part'].mean()
#
# print(f"Дані підготовлено та центровано. N = {len(df_reg)}")
#
# # 4. ПОРІВНЯННЯ МОДЕЛЕЙ
#
# # --- Модель А: Оригінальна (Uncentered) ---
# print("\n>>> MODEL A: ORIGINAL (Uncentered)")
# mod_orig = smf.ols('ln_Y ~ ln_K + ln_L + SC_Part', data=df_reg).fit()
# print(f"Condition Number: {mod_orig.condition_number:.2f}")
# print(f"Intercept: {mod_orig.params['Intercept']:.4f}")
# print(f"Coef Part: {mod_orig.params['SC_Part']:.4f}")
#
# # --- Модель B: Центрована (Centered) ---
# print("\n>>> MODEL B: CENTERED (Mean-Centered)")
# mod_cent = smf.ols('ln_Y ~ ln_K_cent + ln_L_cent + SC_Part_cent', data=df_reg).fit()
# print(mod_cent.summary())
#
# # 5. ДІАГНОСТИКА VIF (Variance Inflation Factor)
# print("\n" + "-"*40)
# print("📊 ДІАГНОСТИКА VIF (Мультиколінеарність)")
# print("-"*40)
#
# # Функція для розрахунку VIF
# def calc_vif(X):
#     vif_data = pd.DataFrame()
#     vif_data["Variable"] = X.columns
#     vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
#     return vif_data
#
# # Готуємо матрицю для VIF (з константою)
# X_cent = df_reg[['ln_K_cent', 'ln_L_cent', 'SC_Part_cent']]
# X_cent['Intercept'] = 1  # statsmodels VIF потребує константу вручну
#
# vif_df = calc_vif(X_cent)
# print(vif_df.to_string(index=False))
#
# print("\n--- ВИСНОВКИ ---")
# cond_drop = mod_orig.condition_number / mod_cent.condition_number
# print(f"1. Condition Number зменшився в {cond_drop:.1f} разів!")
# if mod_cent.condition_number < 30:
#     print("2. Технічна мультиколінеарність усунена повністю (Cond. No < 30).")
# else:
#     print("2. Мультиколінеарність знизилась, але залишається структурною.")
#
# if all(vif_df['VIF'] < 5):
#     print("3. VIF < 5: Коефіцієнти стабільні та надійні.")
# else:
#     print("3. Увага: Деякі VIF > 5, змінні все ще сильно корелюють.")

########################################################################
######## Centering + OLS Test VS Centering + RLM #########
########################################################################
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

print("\n" + "=" * 80)
print("--- ЕТАП: ROBUST REGRESSION (RLM) + CENTERING ---")
print("--- ВИПРАВЛЕННЯ ПРОБЛЕМ З НЕНОРМАЛЬНІСТЮ ЗАЛИШКІВ ---")
print("=" * 80)

# 1. Завантаження даних (Stable 2019)
file_path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
stable_year = 2019

try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print("❌ Файл не знайдено.")
    exit()

# 2. Підготовка та Центрування
reg_data = []

for idx, row in df.iterrows():
    try:
        Y = row[f'GDP_PPP_{stable_year}']
        K = row[f'Capital_Form_{stable_year}']
        L = row[f'Labor_Part_{stable_year}']
        part = row['Participation']

        if any(pd.isna([Y, K, L, part])) or any(v <= 0 for v in [Y, K, L]): continue

        reg_data.append({
            'Country': row['Country'],
            'ln_Y': np.log(Y),
            'ln_K': np.log(K),
            'ln_L': np.log(L),
            'SC_Part': part
        })
    except: continue

df_reg = pd.DataFrame(reg_data)

# Центрування (Mean Centering)
df_reg['ln_K_c'] = df_reg['ln_K'] - df_reg['ln_K'].mean()
df_reg['ln_L_c'] = df_reg['ln_L'] - df_reg['ln_L'].mean()
df_reg['SC_Part_c'] = df_reg['SC_Part'] - df_reg['SC_Part'].mean()

print(f"Дані підготовлено (N={len(df_reg)}). Змінні центровано.")

# 3. Побудова моделей
# Для statsmodels.api (sm) треба вручну додати константу
X = df_reg[['ln_K_c', 'ln_L_c', 'SC_Part_c']]
X = sm.add_constant(X)
y = df_reg['ln_Y']

# --- A. Звичайна OLS (для порівняння) ---
print("\n>>> MODEL A: OLS (Ordinary Least Squares)")
ols_model = sm.OLS(y, X).fit()
print(ols_model.summary())

# --- B. Робастна RLM (Huber-T Norm) ---
print("\n>>> MODEL B: RLM (Robust Linear Model)")
# M=sm.robust.norms.HuberT() зменшує вплив викидів, але не ігнорує їх повністю
rlm_model = sm.RLM(y, X, M=sm.robust.norms.HuberT())
rlm_results = rlm_model.fit()
print(rlm_results.summary())

# 4. АНАЛІЗ ВАГИ (Хто псував картину?)
# RLM присвоює вагу кожному спостереженню (від 0 до 1).
# 1.0 = нормальна країна. < 1.0 = викид (outlier).
print("\n" + "=" * 60)
print("🕵️‍♀️ АНАЛІЗ АНОМАЛІЙ (RLM WEIGHTS)")
print("Кого модель вважає викидом і зменшує довіру до нього?")
print("=" * 60)

df_reg['RLM_Weight'] = rlm_results.weights
df_outliers = df_reg[df_reg['RLM_Weight'] < 0.95].sort_values(by='RLM_Weight')

if not df_outliers.empty:
    print(df_outliers[['Country', 'RLM_Weight', 'ln_Y', 'SC_Part']].to_string(index=False))
else:
    print("✅ Супер! Модель не знайшла суттєвих викидів (всі ваги > 0.95).")

# 5. ПОРІВНЯННЯ КОЕФІЦІЄНТІВ
print("\n" + "-"*60)
print("📊 ПОРІВНЯННЯ КОЕФІЦІЄНТІВ (OLS vs RLM)")
print("-" * 60)
comp_df = pd.DataFrame({
    'Variable': ['Intercept', 'Capital (K)', 'Labor (L)', 'Participation'],
    'OLS_Coef': ols_model.params.values,
    'OLS_Pval': ols_model.pvalues.values,
    'RLM_Coef': rlm_results.params.values,
    'RLM_Pval': rlm_results.pvalues.values
})
# Додаємо зірочки значущості
comp_df['Sig_OLS'] = np.where(comp_df['OLS_Pval'] < 0.05, '✅', '❌')
comp_df['Sig_RLM'] = np.where(comp_df['RLM_Pval'] < 0.05, '✅', '❌')

print(comp_df.round(4)[['Variable', 'OLS_Coef', 'Sig_OLS', 'RLM_Coef', 'Sig_RLM']].to_string(index=False))