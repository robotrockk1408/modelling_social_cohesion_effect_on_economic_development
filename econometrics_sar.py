import pandas as pd
import numpy as np
import libpysal
from spreg import ML_Lag

print("\n" + "=" * 80)
print("--- ФІНАЛЬНИЙ ЕТАП: SAR МОДЕЛЬ (REAL BORDERS & SMART CLEANING) ---")
print("=" * 80)

# ==========================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ==========================================
try:
    # Шляхи до файлів (змініть за потреби)
    DATA_PATH = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
    WEIGHTS_PATH = r'D:\SC_GRP\git_clone\data\analysis\spatial_weights_row_standardized.csv'

    df_master = pd.read_csv(DATA_PATH)
    w_df = pd.read_csv(WEIGHTS_PATH)

    # Підготовка матриці ваг
    w_df.rename(columns={'Unnamed: 0': 'Country_Name'}, inplace=True)
    w_df.set_index('Country_Name', inplace=True)

    print("✅ Файли успішно завантажено.")
    print(f"   - Дані: {len(df_master)} рядків")
    print(f"   - Матриця сусідів: {len(w_df)} країн")

except FileNotFoundError as e:
    print(f"❌ Критична помилка: Файл не знайдено ({e})")
    exit()

# ==========================================
# 2. ПІДГОТОВКА ТА ОЧИЩЕННЯ (SMART DEDUP)
# ==========================================

# Словник назв (ISO2 -> World Bank Name) для уніфікації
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

# Створюємо колонку WB_Name, якщо її немає
if 'WB_Name' not in df_master.columns:
    df_master['WB_Name'] = df_master['Country'].map(iso2_to_wb_name)

# --- ВАШЕ ПОКРАЩЕННЯ: РОЗУМНЕ ВИДАЛЕННЯ ДУБЛІКАТІВ ---
print("\n[Cleaning] Обробка дублікатів...")
if 'Year' in df_master.columns:
    # Сортуємо: Країна А->Я, Рік 2022->2000.
    df_master = df_master.sort_values(by=['WB_Name', 'Year'], ascending=[True, False])
    print("   ✅ Дані відсортовано за роком (найсвіжіші зверху).")
else:
    print("   ⚠️ Увага! Колонка 'Year' відсутня. Вибір запису буде випадковим.")

# Залишаємо тільки перший (найновіший) запис для кожної країни
df_master = df_master.drop_duplicates(subset=['WB_Name'], keep='first')
print(f"   ✅ Дублікати видалено. Залишилося унікальних країн: {len(df_master)}")

# ==========================================
# 3. СИНХРОНІЗАЦІЯ ДАНИХ І МАТРИЦІ
# ==========================================

# Знаходимо перетин країн (ті, що є І в даних, І в матриці)
common_countries = list(set(df_master['WB_Name']).intersection(set(w_df.index)))
common_countries.sort()

if len(common_countries) < 10:
    print(f"\n❌ Помилка: Замало спільних країн ({len(common_countries)}). Перевірте назви.")
    exit()

print(f"\n[Sync] Спільних країн для аналізу: {len(common_countries)}")

# Жорстка фільтрація: залишаємо тільки спільні, у строгому алфавітному порядку
df_final = df_master.set_index('WB_Name').loc[common_countries].reset_index()
w_final_df = w_df.loc[common_countries, common_countries]

# Фінальна перевірка порядку
assert df_final['WB_Name'].tolist() == w_final_df.index.tolist(), "❌ Помилка порядку країн!"

# Створення об'єкта ваг PySAL
w = libpysal.weights.full2W(w_final_df.values, ids=w_final_df.index.tolist())
w.transform = 'r'  # Row-standardization

# ==========================================
# 4. РОЗРАХУНОК ЗМІННИХ МОДЕЛІ
# ==========================================
start_year = 2017
end_year = 2022
col_start = f'GDP_PPP_{start_year}'
col_end = f'GDP_PPP_{end_year}'

# Перевірка наявності колонок ВВП
if col_start not in df_final.columns or col_end not in df_final.columns:
    print(f"\n❌ Помилка: Відсутні колонки ВВП ({col_start}, {col_end})")
    print(f"Доступні: {[c for c in df_final.columns if 'GDP' in c]}")
    exit()

# Розрахунок темпу росту та логарифму початкового ВВП
df_final['Growth'] = (np.log(df_final[col_end]) - np.log(df_final[col_start])) / (end_year - start_year)
df_final['ln_Initial'] = np.log(df_final[col_start])

# ==========================================
# 5. ЗАПУСК SAR МОДЕЛЕЙ
# ==========================================
factors_to_test = ['Bridging', 'Participation', 'Connectedness_std']
results = []
y = df_final['Growth'].values.reshape(-1, 1)

print("\n[Modeling] Запуск моделей Spatial Autoregression...")

for fac in factors_to_test:
    if fac not in df_final.columns:
        print(f"   ⚠️ Фактор {fac} відсутній, пропускаємо.")
        continue

    # X = [Initial GDP, Factor]
    x = df_final[['ln_Initial', fac]].values
    name_x = ['ln_Initial', fac]

    try:
        # ML_Lag - це SAR модель (Spatial Lag Model)
        model = ML_Lag(y, x, w=w, name_y='Growth', name_x=name_x)

        results.append({
            'Model': f'SAR + {fac}',
            'Rho (Spillover)': model.rho,
            'Rho P-val': model.z_stat[0][1],
            'Factor Coef': model.betas[2][0],
            'Factor P-val': model.z_stat[3][1],
            'AIC': model.aic,
            'Pseudo R2': model.pr2
        })
    except Exception as e:
        print(f"   ❌ Помилка при розрахунку {fac}: {e}")

# ==========================================
# 6. ВИВІД РЕЗУЛЬТАТІВ
# ==========================================
if results:
    res_df = pd.DataFrame(results).sort_values('AIC')

    print("\n" + "-" * 90)
    print("🏆 РЕЗУЛЬТАТИ ПОРІВНЯННЯ ПРОСТОРОВИХ МОДЕЛЕЙ")
    print("-" * 90)
    # Форматування для красивого виводу
    print(res_df[['Model', 'Rho (Spillover)', 'Rho P-val', 'Factor Coef', 'Factor P-val', 'AIC']].round(4).to_string(
        index=False))

    best = res_df.iloc[0]
    print("\n--- АНАЛІТИЧНИЙ ВИСНОВОК ---")
    print(f"1. Найкраща модель (за AIC): {best['Model']}")

    rho_val = best['Rho (Spillover)']
    rho_p = best['Rho P-val']

    if rho_p < 0.1:
        print(f"2. ✅ ЕФЕКТ СУСІДСТВА ПІДТВЕРДЖЕНО (Rho = {rho_val:.3f}, p < 0.1)!")
        print("   Використання бінарної матриці кордонів дало результат.")
        print("   Це доводить, що економічний ріст в Європі має виражений просторовий характер:")
        print("   успіх сусідів статистично значимо 'підтягує' країну.")
    else:
        print(f"2. ⚠️ Ефект сусідства слабкий (Rho = {rho_val:.3f}, p > 0.1).")
        print("   Навіть з реальними кордонами 'зараження ростом' не є статистично значущим у цей період.")

    print(f"3. Вплив фактору {best['Model'].split('+ ')[1]}:")
    print(f"   Коефіцієнт: {best['Factor Coef']:.4f} (P-value: {best['Factor P-val']:.4f})")

else:
    print("\n⚠️ Жодна модель не була розрахована.")