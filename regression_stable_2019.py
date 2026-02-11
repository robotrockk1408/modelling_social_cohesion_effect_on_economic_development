import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

print("\n" + "=" * 80)
print("--- ЕТАП: СТРУКТУРНЕ МОДЕЛЮВАННЯ (STABLE 2019) ---")
print("--- ТЕСТУВАННЯ 4 КОНФІГУРАЦІЙ ---")
print("=" * 80)

# 1. Налаштування
file_path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
stable_year = 2019

# 2. Завантаження
try:
    df = pd.read_csv(file_path)
    print(f"✅ Дані завантажено. Всього країн: {len(df)}")
except FileNotFoundError:
    print("❌ Файл не знайдено.")
    exit()

# 3. Підготовка даних (Log-Log + Social Factors)
reg_data = []

print(f"Формування вибірки на базі {stable_year} року...")

for idx, row in df.iterrows():
    try:
        # Економіка (2019)
        Y = row[f'GDP_PPP_{stable_year}']
        K = row[f'Capital_Form_{stable_year}']
        L = row[f'Labor_Part_{stable_year}']
        H = row[f'Edu_Exp_{stable_year}']  # Людський капітал (Освіта)

        # Соціальні фактори (Static for the wave)
        sc_part = row['Participation']
        sc_link_std = row['Linking_std']
        sc_bridge = row['Bridging']
        sc_link = row['Linking']

        # Перевірка на пропуски (щоб всі моделі мали однакову N)
        # Перевіряємо ВСІ змінні, які будуть хоча б в одній моделі
        check_vars = [Y, K, L, H, sc_part, sc_link_std, sc_bridge, sc_link]
        if any(pd.isna(v) for v in check_vars) or any(v <= 0 for v in [Y, K, L, H]):
            continue

        # Логарифмування
        reg_data.append({
            'Country': row['Country'],
            'ln_Y': np.log(Y),
            'ln_K': np.log(K),
            'ln_L': np.log(L),
            'ln_H': np.log(H),
            'SC_Participation': sc_part,
            'SC_Linking_std': sc_link_std,
            'SC_Bridging': sc_bridge,
            'SC_Linking': sc_link
        })

    except KeyError:
        continue

df_reg = pd.DataFrame(reg_data)
print(f"✅ Дані підготовлено. Кількість країн (N): {len(df_reg)}")

# ---------------------------------------------------------
# МОДЕЛЬ 1: Базова Кобба-Дугласа (K + L)
# ---------------------------------------------------------
print("\n" + "-" * 50)
print("MODEL 1: Basic Cobb-Douglas (ln_Y ~ ln_K + ln_L)")
print("-" * 50)

model_1 = smf.ols('ln_Y ~ ln_K + ln_L', data=df_reg).fit()
print(model_1.summary())

# ---------------------------------------------------------
# МОДЕЛЬ 2: Розширена Солоу (+ Human Capital)
# ---------------------------------------------------------
print("\n" + "-" * 50)
print("MODEL 2: Augmented Solow (ln_Y ~ ln_K + ln_L + ln_H)")
print("-" * 50)

model_2 = smf.ols('ln_Y ~ ln_K + ln_L + ln_H', data=df_reg).fit()
print(model_2.summary())

# ---------------------------------------------------------
# МОДЕЛЬ 3: Соціально-економічна (+ Participation)
# ---------------------------------------------------------
print("\n" + "-" * 50)
print("MODEL 3: Social Cohesion Model (+ SC_Participation)")
print("-" * 50)

model_3 = smf.ols('ln_Y ~ ln_K + ln_L + ln_H + SC_Participation', data=df_reg).fit()
print(model_3.summary())

# ---------------------------------------------------------
# МОДЕЛЬ 4: Активність
# ln_Y ~ ln_K + ln_L + SC_Participation
# ---------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 4: Participation Driven (K, L, Part)")
print("-" * 60)
model_4 = smf.ols('ln_Y ~ ln_K + ln_L + SC_Participation', data=df_reg).fit()
print(model_4.summary())

# ---------------------------------------------------------
# МОДЕЛЬ 5: Активність + Поляризація
# ln_Y ~ ln_K + ln_L + SC_Participation + SC_Linking_std
# ---------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 5: Participation & Polarization (K, L, Part, Link_STD)")
print("-" * 60)
model_5 = smf.ols('ln_Y ~ ln_K + ln_L + SC_Participation + SC_Linking_std', data=df_reg).fit()
print(model_5.summary())

# ---------------------------------------------------------
# МОДЕЛЬ 6: Активність + Відкритість
# ln_Y ~ ln_K + ln_L + SC_Participation + SC_Bridging
# ---------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 6: Participation & Bridging (K, L, Part, Bridging)")
print("-" * 60)
model_6 = smf.ols('ln_Y ~ ln_K + ln_L + SC_Participation + SC_Bridging', data=df_reg).fit()
print(model_6.summary())

# ---------------------------------------------------------
# МОДЕЛЬ 7: Довіра + Поляризація (Без Активності)
# ln_Y ~ ln_K + ln_L + SC_Linking + SC_Linking_std
# ---------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 7: Trust & Polarization (K, L, Linking, Link_STD)")
print("-" * 60)
model_7 = smf.ols('ln_Y ~ ln_K + ln_L + SC_Linking + SC_Linking_std', data=df_reg).fit()
print(model_7.summary())

# ---------------------------------------------------------
# ПОРІВНЯЛЬНА ТАБЛИЦЯ
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("📊 ПОРІВНЯННЯ ЕФЕКТИВНОСТІ МОДЕЛЕЙ")
print("=" * 60)

comparison = pd.DataFrame({
    'Model': ['1. Basic (K,L)', '2. Human Cap (K,L,H)', '3. Social (K,L,H,Part)'],
    'Adj. R-squared': [model_1.rsquared_adj, model_2.rsquared_adj, model_3.rsquared_adj],
    'AIC': [model_1.aic, model_2.aic, model_3.aic],  # Менше = краще
    'N_Obs': [model_1.nobs, model_2.nobs, model_3.nobs]
})

print(comparison.round(3).to_string(index=False))

# Розрахунок приросту
delta_h = model_2.rsquared_adj - model_1.rsquared_adj
delta_sc = model_3.rsquared_adj - model_2.rsquared_adj

print("\n--- ВИСНОВКИ ---")
print(f"🔹 Вплив освіти (H) додав до пояснення ВВП: {delta_h * 100:.1f}%")
print(f"🔥 Вплив активності (Participation) додав ще: {delta_sc * 100:.1f}%")

if model_3.pvalues['SC_Participation'] < 0.05:
    print("✅ Фактор громадянської активності є статистично значущим!")
else:
    print("⚠️ Фактор громадянської активності не є статистично значущим у цій специфікації.")