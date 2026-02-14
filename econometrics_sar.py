import pandas as pd
import numpy as np
import libpysal
from spreg import ML_Lag

print("\n" + "=" * 80)
print("--- ФІНАЛЬНИЙ ЕТАП: SAR МОДЕЛЬ (CLEAN MATRIX) ---")
print("=" * 80)

# ==========================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ==========================================
try:
    DATA_PATH = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
    WEIGHTS_PATH = r'D:\SC_GRP\git_clone\data\analysis\spatial_weights_row_standardized.csv'

    df_master = pd.read_csv(DATA_PATH)
    w_df = pd.read_csv(WEIGHTS_PATH)

    w_df.rename(columns={'Unnamed: 0': 'Country_Name'}, inplace=True)
    w_df.set_index('Country_Name', inplace=True)

    # --- ВИПРАВЛЕННЯ: ЧИСТКА МАТРИЦІ ВІД ОСТРОВІВ ОДРАЗУ ---
    # Видаляємо Ірландію, Мальту, Кіпр та Британію з матриці ваг, якщо вони там є
    islands_to_drop = ['Ireland', 'Malta', 'Cyprus', 'United Kingdom', 'Iceland', 'Estonia', 'Latvia', 'Ukraine']
    existing_islands = [c for c in islands_to_drop if c in w_df.index]

    if existing_islands:
        print(f"🧹 Видаляємо острови з матриці ваг: {existing_islands}")
        w_df = w_df.drop(index=existing_islands, columns=existing_islands)
    # -------------------------------------------------------

    print("✅ Файли успішно завантажено та почищено.")
    print(f"   - Дані: {len(df_master)} рядків")
    print(f"   - Матриця сусідів: {len(w_df)} країн")

except FileNotFoundError as e:
    print(f"❌ Критична помилка: Файл не знайдено ({e})")
    exit()

# ==========================================
# 2. ПІДГОТОВКА ТА ОЧИЩЕННЯ
# ==========================================

# Словник назв
iso2_to_wb_name = {
    'UA': 'Ukraine', 'DE': 'Germany', 'PL': 'Poland', 'CZ': 'Czechia',
    'SK': 'Slovak Republic', 'HU': 'Hungary', 'RO': 'Romania', 'SE': 'Sweden',
    'NL': 'Netherlands', 'DK': 'Denmark', 'FR': 'France', 'ES': 'Spain',
    'IT': 'Italy', 'PT': 'Portugal', 'BG': 'Bulgaria', 'HR': 'Croatia',
    'SI': 'Slovenia', 'AT': 'Austria', 'BE': 'Belgium', 'CY': 'Cyprus',
    'EE': 'Estonia', 'FI': 'Finland', 'IE': 'Ireland', 'LV': 'Latvia',
    'LT': 'Lithuania', 'LU': 'Luxembourg', 'MT': 'Malta', 'GB': 'United Kingdom',
    'GR': 'Greece'
}

if 'WB_Name' not in df_master.columns:
    df_master['WB_Name'] = df_master['Country'].map(iso2_to_wb_name)

# --- МАНУАЛЬНЕ ВИКЛЮЧЕННЯ З ДАНИХ ---
# Також видаляємо їх з датафрейму, щоб не було спроб матчингу
df_master = df_master[~df_master['WB_Name'].isin(islands_to_drop)]

# --- АГРЕГАЦІЯ ДАНИХ (СЕРЕДНЄ) ---
print("\n[Aggregation] Згортання панельних даних...")
start_year = 2017
end_year = 2022
col_start = f'GDP_PPP_{start_year}'
col_end = f'GDP_PPP_{end_year}'
factors_to_test = ['Bridging', 'Participation', 'Civic', 'Linking', 'Linking_std']

agg_rules = {col_start: 'first', col_end: 'first'}
for fac in factors_to_test:
    if fac in df_master.columns:
        agg_rules[fac] = 'mean'

df_unique = df_master.groupby('WB_Name').agg(agg_rules).reset_index()
print(f"   ✅ Дані згорнуто. Унікальних країн: {len(df_unique)}")

# ==========================================
# 3. СИНХРОНІЗАЦІЯ ДАНИХ І МАТРИЦІ
# ==========================================

common_countries = list(set(df_unique['WB_Name']).intersection(set(w_df.index)))
common_countries.sort()

# Фінальна перевірка на зв'язність
w_temp_df = w_df.loc[common_countries, common_countries]
w_temp = libpysal.weights.full2W(w_temp_df.values, ids=w_temp_df.index.tolist())

# Перевірка на disconnected components
if w_temp.n_components > 1:
    print(f"\n⚠️ УВАГА: Матриця все ще розірвана на {w_temp.n_components} частин!")
    print("   Це може впливати на результати (острови або кластери без зв'язку).")
    # Тут можна додати логіку видалення менших компонент, але поки просто попередимо.

if len(common_countries) < 10:
    print(f"❌ Помилка: Замало країн ({len(common_countries)}).")
    exit()

# Фінальна вибірка
df_final = df_unique.set_index('WB_Name').loc[common_countries].reset_index()
w_final_df = w_df.loc[common_countries, common_countries]

# Матриця ваг
w = libpysal.weights.full2W(w_final_df.values, ids=w_final_df.index.tolist())
w.transform = 'r'

print(f"\n[Final] Готові до моделювання: {len(df_final)} країн.")

# --- ВИВІД СПИСКУ СУСІДІВ ---
print("\n" + "-" * 40)
print("🗺️  ФІНАЛЬНА КАРТА СУСІДІВ (W)")
print("-" * 40)
for country in w.id_order:
    neighbors = w.neighbors[country]
    print(f"{country:<15} -> {neighbors}")
print("-" * 40)

# ==========================================
# 4. РОЗРАХУНОК ЗМІННИХ + ЦЕНТРУВАННЯ
# ==========================================
df_final['Growth'] = (np.log(df_final[col_end]) - np.log(df_final[col_start])) / (end_year - start_year)
df_final['ln_Initial'] = np.log(df_final[col_start])

# ЦЕНТРУВАННЯ (Як в OLS - це може допомогти стабілізувати результати)
df_final['ln_Initial_c'] = df_final['ln_Initial'] - df_final['ln_Initial'].mean()

# ==========================================
# 5. ЗАПУСК SAR МОДЕЛЕЙ
# ==========================================
results = []
y = df_final['Growth'].values.reshape(-1, 1)

print("\n[Modeling] Запуск моделей Spatial Autoregression...")

for fac in factors_to_test:
    if fac not in df_final.columns:
        continue

    # Використовуємо ЦЕНТРОВАНЕ ВВП
    x = df_final[['ln_Initial_c', fac]].values
    name_x = ['ln_Initial_c', fac]

    try:
        model = ML_Lag(y, x, w=w, name_y='Growth', name_x=name_x)

        rho_val = model.rho
        rho_p = model.z_stat[3][1]
        factor_coef = model.betas[2][0]
        factor_p = model.z_stat[2][1]

        results.append({
            'Model': f'SAR + {fac}',
            'Rho (Spillover)': rho_val,
            'Rho P-val': rho_p,
            'Factor Coef': factor_coef,
            'Factor P-val': factor_p,
            'AIC': model.aic
        })
    except Exception as e:
        print(f"   ❌ Помилка {fac}: {e}")

# ==========================================
# 6. ВИВІД РЕЗУЛЬТАТІВ ТА ЗВІТУ
# ==========================================
if results:
    res_df = pd.DataFrame(results).sort_values('AIC')

    print("\n" + "-" * 90)
    print("🏆 РЕЗУЛЬТАТИ ПОРІВНЯННЯ ПРОСТОРОВИХ МОДЕЛЕЙ")
    print("-" * 90)
    print(res_df[['Model', 'Rho (Spillover)', 'Rho P-val', 'Factor Coef', 'Factor P-val', 'AIC']].round(4).to_string(
        index=False))

    best = res_df.iloc[0]
    best_factor_name = best['Model'].split('+ ')[1]

    print("\n" + "=" * 80)
    print(f"📄 ДЕТАЛЬНИЙ ЗВІТ ДЛЯ НАЙКРАЩОЇ МОДЕЛІ: {best['Model']}")
    print("=" * 80)

    x_best = df_final[['ln_Initial_c', best_factor_name]].values
    name_x_best = ['ln_Initial_c', best_factor_name]
    best_sar_model = ML_Lag(y, x_best, w=w, name_y='Growth', name_x=name_x_best)
    print(best_sar_model.summary)
else:
    print("⚠️ Немає результатів.")