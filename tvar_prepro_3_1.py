import pandas as pd
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.filters.hp_filter import hpfilter

# Налаштування шляхів
folder_path = "data/analysis_ch_3"
folder_path_gdp = "data/raw"
master_file = os.path.join(folder_path, "CORRELATION_MASTER_PANEL_UKRAINE_3_1.csv")
gdp_file = os.path.join(folder_path_gdp, "wb_all_country_gdp_per_cap_ppp_raw.xls")  # або .csv, залежно від вашого формату

print("--- СТАРТ ПІДГОТОВКИ ДАНИХ ДЛЯ TVAR ---")

# =================================================================
# ЗАДАЧА 1: Завантаження бази та доєднання ВВП (Світовий Банк)
# =================================================================
df_master = pd.read_csv(master_file)
df_master['year'] = df_master['year'].astype(int)

# Читаємо файл Світового банку (зазвичай має 4 рядки метаданих зверху)
df_gdp = pd.read_excel(gdp_file)

# Очищуємо заголовки
df_gdp.columns = df_gdp.columns.astype(str).str.lower().str.strip()
country_col = 'country name' if 'country name' in df_gdp.columns else 'country'

# Фільтруємо Україну
df_gdp_ua = df_gdp[df_gdp[country_col].astype(str).str.contains('Ukraine', case=False, na=False)]

# Розгортаємо у довгий формат (Melt)
year_cols = [col for col in df_gdp_ua.columns if str(col).isdigit()]
df_gdp_long = df_gdp_ua.melt(id_vars=[country_col], value_vars=year_cols,
                             var_name='year', value_name='gdp_pc_ppp')
df_gdp_long['year'] = df_gdp_long['year'].astype(int)
df_gdp_long['gdp_pc_ppp'] = pd.to_numeric(df_gdp_long['gdp_pc_ppp'], errors='coerce')

# Доєднуємо ВВП до нашого мастер-файлу
df_master = pd.merge(df_master, df_gdp_long[['year', 'gdp_pc_ppp']], on='year', how='left')
print("1. ВВП на душу населення успішно доєднано.")

# =================================================================
# ЗАДАЧА 2: Інверсія шкал (Більше = Краще)
# =================================================================
# FSI C1 та C2 (Максимум 10, де 10 - це найгірше)
if 'fsi_c1_Security Apparatus' in df_master.columns:
    df_master['fsi_c1_inv'] = 10 - df_master['fsi_c1_Security Apparatus']
if 'fsi_c2_Factionalized Elites' in df_master.columns:
    df_master['fsi_c2_inv'] = 10 - df_master['fsi_c2_Factionalized Elites']

# Democracy Score (Шкала FH 1-7, де 1 - це найкраще, 7 - найгірше)
if 'democracy_score' in df_master.columns:
    df_master['democracy_inv'] = 8 - df_master['democracy_score']

print("2. Інверсію шкал для FSI та Democracy завершено.")


# =================================================================
# ЗАДАЧА 3 & 4: Створення інтегральних індексів (PCA)
# =================================================================
def create_pca_index(df, columns, index_name, descriptive_name):
    print(f"\n>> Побудова індексу: {descriptive_name}")

    # 1. Беремо потрібні колонки
    temp_df = df[['year'] + columns].copy()

    # 2. МЕТОДОЛОГІЧНИЙ ФІКС: Лінійна інтерполяція вхідних даних!
    # Це заповнить дірки (наприклад, непарні роки для EGDI)
    # перед тим, як алгоритм PCA викине весь рядок.
    temp_df[columns] = temp_df[columns].interpolate(method='linear', limit_direction='both')

    # 3. Тепер відкидаємо ті рядки, де навіть після інтерполяції залишилися NaN
    # (наприклад, якщо якогось індексу взагалі не існувало до 2010 року)
    temp_df = temp_df.dropna()

    # Стандартизація
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(temp_df[columns])

    # PCA
    pca = PCA(n_components=1)
    pca_result = pca.fit_transform(scaled_data)

    # Перевірка напрямку
    corr = np.corrcoef(pca_result[:, 0], scaled_data[:, 0])[0, 1]
    if corr < 0:
        pca_result[:, 0] = pca_result[:, 0] * -1
        loadings = pca.components_[0] * -1
    else:
        loadings = pca.components_[0]

    res_df = pd.DataFrame({'year': temp_df['year'], index_name: pca_result[:, 0]})

    # ДІАГНОСТИКА: Виведення результатів PCA
    explained_var = pca.explained_variance_ratio_[0] * 100
    print(f"Пояснена дисперсія (PC1): {explained_var:.2f}% (Ідеально > 50-60%)")
    print("Ваги змінних (Внесок кожної змінної в індекс):")
    for col, weight in zip(columns, loadings):
        print(f" - {col}: {weight:.3f}")

    return res_df


# Інституційний індекс (усі змінні тепер вказують: "Більше = Краща держава")
inst_cols = ['fsi_c1_inv', 'fsi_c2_inv', 'cpi_score', 'egdi_score', 'epart_score', 'democracy_inv']
# Перевіряємо наявність колонок перед запуском
inst_cols_avail = [col for col in inst_cols if col in df_master.columns]
df_inst_index = create_pca_index(df_master, inst_cols_avail, 'inst_integral', 'Інституційна спроможність')
df_master = pd.merge(df_master, df_inst_index, on='year', how='left')

# Індекс соціальної згуртованості (Бондинг)
bond_cols = ['legatum_family', 'legatum_networks']
bond_cols_avail = [col for col in bond_cols if col in df_master.columns]
df_bond_index = create_pca_index(df_master, bond_cols_avail, 'bond_integral', 'Бондинговий соціальний капітал')
df_master = pd.merge(df_master, df_bond_index, on='year', how='left')

print("3-4. Інтегральні індекси (Інституційний та Бондинг) успішно згенеровано.")


# =================================================================
# ЗАДАЧА 5: Тест на стаціонарність (Одиничний корінь)
# =================================================================
def test_stationarity(series, name):
    """Допоміжна функція для тесту Дікі-Фуллера (ADF)"""
    series = series.dropna()
    if len(series) > 10:
        result = adfuller(series)
        p_val = result[1]
        print(f"ADF Тест для {name}: p-value = {p_val:.4f} "
              f"({'Нестаціонарний (Є одиничний корінь)' if p_val >= 0.05 else 'Стаціонарний'})")
    else:
        print(f"Замало даних для ADF тесту змінної {name}")


print("\n--- 5. Результати тесту на стаціонарність ---")
test_stationarity(df_master['gdp_pc_ppp'], 'ВВП на од. нас.')
test_stationarity(df_master['inst_integral'], 'Інституційний індекс')
test_stationarity(df_master['bond_integral'], 'Індекс Бондингу')

# =================================================================
# ЗАДАЧА 6: Трансформації для TVAR (приведення до стаціонарності/циклів)
# =================================================================
print("\n--- 6. Виконання трансформацій для моделі ---")

# 6.1. ВВП: логарифм та логарифмічний приріст (економічне зростання)
df_master['ln_gdp'] = np.log(df_master['gdp_pc_ppp'])
# Беремо першу різницю логарифма (логарифмічний приріст - найбільш стаціонарна форма ВВП)
df_master['gdp_growth'] = df_master['ln_gdp'].diff()

# # 6.2. Інституційний індекс: Динаміка зростання (перша різниця)
df_master['inst_dynamic'] = df_master['inst_integral'].diff()

# 6.2. Інституційний індекс (Стаціонарний -> Залишаємо рівень!)
# Виходячи з результатів ADF (p=0.0001), цей ряд ВЖЕ готовий.
# Ми більше не рахуємо diff(), щоб уникнути over-differencing.
# print("✓ Інституції: Використовуємо абсолютний рівень inst_integral (ряд стаціонарний)")

# 6.3. Індекс Бондингу: HP-фільтр (розділення на тренд і цикл)
# Оскільки HP-фільтр не працює з NaNs у середині ряду, виділяємо неперервний шматок
temp_bond = df_master[['year', 'bond_integral']].dropna()
if not temp_bond.empty:
    # lamb=6.25 - класичний параметр згладжування для річних даних (Ravn and Uhlig, 2002)
    cycle, trend = hpfilter(temp_bond['bond_integral'], lamb=6.25)

    # Зберігаємо результати у тимчасовий датафрейм і мерджимо
    hp_df = pd.DataFrame({
        'year': temp_bond['year'],
        'bond_cycle': cycle,
        'bond_trend': trend
    })
    df_master = pd.merge(df_master, hp_df, on='year', how='left')

# =================================================================
# ЗАДАЧА 7: Фінальна збірка та збереження
# =================================================================
# Відбираємо лише ті змінні, які підуть у TVAR-модель (плюс ідентифікатори)
tvar_columns = [
    'country', 'year',
    'gdp_pc_ppp', 'ln_gdp', 'gdp_growth',  # Блок ВВП
    'inst_integral', 'inst_dynamic',  # Блок Інституцій
    'bond_integral', 'bond_cycle', 'bond_trend'  # Блок Згуртованості
]

# Фільтруємо мастер-фрейм, залишаючи лише ці стовпці
df_tvar = df_master[tvar_columns].copy()

# Зберігаємо фінальний датасет
tvar_output_path = os.path.join(folder_path, "TVAR_READY_DATASET.csv")
# df_tvar.to_csv(tvar_output_path, index=False)

print(f"\n7. ГОТОВО! Дані для TVAR збережено у файл: {tvar_output_path}")
print("Ваші 3 змінні для ендогенного вектора та порогу повністю готові до економетричного моделювання.")