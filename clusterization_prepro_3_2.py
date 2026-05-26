import pandas as pd
import numpy as np
import os

# ==========================================
# 1. НАЛАШТУВАННЯ ТА ДОПОМІЖНІ ФУНКЦІЇ
# ==========================================

DATA_DIR = "data/raw_3_2"

STANDARD_REGIONS = [
    'Вінницька', 'Волинська', 'Дніпропетровська', 'Донецька', 'Житомирська',
    'Закарпатська', 'Запорізька', 'Івано-Франківська', 'Кіровоградська',
    'Луганська', 'Львівська', 'Миколаївська', 'Одеська', 'Полтавська',
    'Рівненська', 'Сумська', 'Тернопільська', 'Харківська', 'Херсонська',
    'Хмельницька', 'Черкаська', 'Чернівецька', 'Чернігівська',
    'Київ та Київська область'
]

def clean_region_name(name):
    """Очищення назв регіонів та агрегація Київського макрорегіону"""
    if pd.isna(name):
        return None
    name = str(name).strip().replace("I", "І").replace("область", "").strip()

    if "Київ" in name:
        return 'Київ та Київська область'

    for std_name in STANDARD_REGIONS:
        if std_name in name:
            return std_name
    return None

def aggregate_kyiv(df, index_col, value_cols, agg_funcs):
    """Стара функція для файлів у широкому форматі з примусовою типізацією"""
    df[index_col] = df[index_col].apply(clean_region_name)

    # Ізоляція пам'яті для уникнення SettingWithCopyWarning
    df = df.dropna(subset=[index_col]).copy()

    # Примусова конвертація колонок значень у числовий формат (тире -> NaN)
    for col in value_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df.groupby(index_col, as_index=False).agg(agg_funcs)

def process_ukrstat_panel(filepath, prefix, years=[2021, 2024]):
    """
    Універсальна евристична функція для обробки панельних даних Держстату.
    Стійка до структурного дрейфу (плаваючих індексів та дублювання колонок).
    """
    df = pd.read_excel(filepath)
    df.columns = [str(c).strip() for c in df.columns]

    # 1. Знаходження просторової вісі (Евристика максимізації збігів)
    region_col = None
    max_matches = 0
    for col in df.columns:
        matches = df[col].apply(clean_region_name).notna().sum()
        if matches > max_matches:
            max_matches = matches
            region_col = col

    if not region_col:
        print(f"Помилка: Не знайдено колонку регіонів у {filepath}")
        return pd.DataFrame(columns=['Регіон'])

    df['Регіон'] = df[region_col].apply(clean_region_name)
    df = df.dropna(subset=['Регіон']).copy()

    # 2. Знаходження часової вісі (Евристика перетину множин)
    year_col = None
    for col in df.columns:
        try:
            unique_vals = pd.to_numeric(df[col], errors='coerce').dropna().unique()
            if any(y in years for y in unique_vals):
                year_col = col
                break
        except:
            continue

    if not year_col:
        print(f"Помилка: Не знайдено колонку років у {filepath}")
        return pd.DataFrame(columns=['Регіон'])

    # Фільтруємо лише необхідні роки
    df[year_col] = pd.to_numeric(df[year_col], errors='coerce')
    df = df[df[year_col].isin(years)].copy()

    # 3. Знаходження значень (Лексичний пошук)
    value_col = None
    for col in df.columns:
        if 'значення' in col.lower():
            value_col = col
            break

    if not value_col:
        print(f"Помилка: Не знайдено колонку 'Значення' у {filepath}")
        return pd.DataFrame(columns=['Регіон'])

    # Очищення значень (примусова типізація)
    df[value_col] = pd.to_numeric(df[value_col], errors='coerce')

    # Конвертація Long -> Wide з агрегацією
    df_wide = df.pivot_table(index='Регіон',
                             columns=year_col,
                             values=value_col,
                             aggfunc='sum').reset_index()

    df_wide.columns = ['Регіон'] + [f"{prefix}_{int(y)}" for y in df_wide.columns[1:]]
    return df_wide

# ==========================================
# 2. ЗАВАНТАЖЕННЯ ДАНИХ
# ==========================================
print("Ініціалізація завантаження та парсингу матриць...")

# --- 2.1. local_cooperation_level ---
df_coop = pd.read_excel(os.path.join(DATA_DIR, "local_cooperation_level.xlsx"))
df_coop.columns = df_coop.columns.astype(str)
df_coop = aggregate_kyiv(df_coop, index_col='Регіон', value_cols=['2021', '2024'], agg_funcs={'2021': 'mean', '2024': 'mean'})
df_coop = df_coop.rename(columns={'2021': 'coop_2021', '2024': 'coop_2024'})

# --- 2.2. social_toleracy_level ---
df_tol = pd.read_excel(os.path.join(DATA_DIR, "social_toleracy_level.xlsx"))
df_tol.columns = df_tol.columns.astype(str)
df_tol = aggregate_kyiv(df_tol, index_col='Регіон', value_cols=['2021', '2024'], agg_funcs={'2021': 'mean', '2024': 'mean'})
df_tol = df_tol.rename(columns={'2021': 'tol_2021', '2024': 'tol_2024'})

# --- 2.3. unified_volunteer_hubs ---
df_vol_raw = pd.read_csv(os.path.join(DATA_DIR, "unified_volunteer_hubs.csv"))

# ЕВРИСТИЧНА АПРОКСИМАЦІЯ ДЛЯ СУМСЬКОЇ ОБЛАСТІ
sumy_data = df_vol_raw[df_vol_raw['Region'] == 'Сумська']

if not sumy_data.empty:
    # Створюємо словник для швидкого пошуку значень за роками
    sumy_dict = sumy_data.set_index('Year')['New_Volunteer_Hubs'].to_dict()

    # 1. Апроксимація 2021 (Базовий рівень: середнє за 2015-2017)
    pre_war_years = [y for y in sumy_dict.keys() if y < 2021]
    if pre_war_years:
        vol_2021_approx = np.mean([sumy_dict[y] for y in pre_war_years])
    else:
        vol_2021_approx = 0

    # 2. Апроксимація 2024 (Лінійна інтерполяція між 2023 та 2025)
    if 2023 in sumy_dict and 2025 in sumy_dict:
        vol_2024_approx = (sumy_dict[2023] + sumy_dict[2025]) / 2
    else:
        # Запобіжник, якщо 2025 раптом відсутній
        war_years = [y for y in sumy_dict.keys() if y >= 2022 and y != 2024]
        vol_2024_approx = np.mean([sumy_dict[y] for y in war_years]) if war_years else 0

    # Ін'єкція відновлених даних у сирий датафрейм
    new_rows = pd.DataFrame({
        'Region': ['Сумська', 'Сумська'],
        'Year': [2021, 2024],
        'New_Volunteer_Hubs': [vol_2021_approx, vol_2024_approx]
    })
    df_vol_raw = pd.concat([df_vol_raw, new_rows], ignore_index=True)

# Продовжуємо стандартну обробку
df_vol = df_vol_raw[df_vol_raw['Year'].isin([2021, 2024])]
df_vol_wide = df_vol.pivot_table(index='Region', columns='Year', values='New_Volunteer_Hubs',
                                 aggfunc='sum').reset_index()
df_vol_wide.columns = [str(col) for col in df_vol_wide.columns]
df_vol = aggregate_kyiv(df_vol_wide, index_col='Region', value_cols=['2021', '2024'],
                        agg_funcs={'2021': 'sum', '2024': 'sum'})
df_vol = df_vol.rename(columns={'Region': 'Регіон', '2021': 'vol_2021', '2024': 'vol_2024'})

# --- 2.4. share_violent_crime_calls ---
df_crime = pd.read_excel(os.path.join(DATA_DIR, "share_violent_crime_calls.xlsx"))
df_crime.columns = df_crime.columns.astype(str)
df_crime = aggregate_kyiv(df_crime, index_col='Регіон', value_cols=['2021', '2024'], agg_funcs={'2021': 'mean', '2024': 'mean'})
df_crime = df_crime.rename(columns={'2021': 'crime_2021', '2024': 'crime_2024'})

# --- 2.5-2.7. Економічні метрики (Панельний формат Держстату) ---
df_inv = process_ukrstat_panel(os.path.join(DATA_DIR, "capital_investment.xlsx"), prefix='inv')
df_prof = process_ukrstat_panel(os.path.join(DATA_DIR, "net_profit_firms.xlsx"), prefix='prof')
df_emp = process_ukrstat_panel(os.path.join(DATA_DIR, "n_employed_firms.xlsx"), prefix='emp')

# --- 2.8. Інноваційні підприємства 2020 (Панельний формат Держстату) ---
df_inno = process_ukrstat_panel(os.path.join(DATA_DIR, "innovative_activity_firms.xlsx"), prefix='inno', years=[2020])

# --- 2.9. Статистика кластерів 2024 ---
df_clust = pd.read_excel(os.path.join(DATA_DIR, "cluster_stats_2024.xlsx"))
df_clust['Регіон'] = df_clust['Регіон/Індикатор'].apply(clean_region_name)
df_clust_clean = df_clust[['Регіон', 'Кількість учасників КС', 'Кількість інноваційно активних промислових підприємств за регіонами ']].copy()
df_clust_clean = df_clust_clean.rename(columns={
    'Кількість учасників КС': 'cluster_participants_2024',
    'Кількість інноваційно активних промислових підприємств за регіонами ': 'inno_2024'
})
df_clust_clean = df_clust_clean.groupby('Регіон', as_index=False).sum()

# ==========================================
# 3. ІНТЕГРАЦІЯ (MERGE) ТА НОРМУВАННЯ
# ==========================================
print("Консолідація просторової матриці та розрахунок відносних показників...")

master_df = pd.DataFrame({'Регіон': STANDARD_REGIONS})
dataframes_to_merge = [df_coop, df_tol, df_vol, df_crime, df_inv, df_prof, df_emp, df_inno, df_clust_clean]

for df_part in dataframes_to_merge:
    master_df = master_df.merge(df_part, on='Регіон', how='left')

# --- НОРМУВАННЯ МЕТРИК ВІСІ Y (Економічна стійкість) ---
master_df['inv_per_emp_2021'] = master_df['inv_2021'] / master_df['emp_2021']
master_df['inv_per_emp_2024'] = master_df['inv_2024'] / master_df['emp_2024']

master_df['prof_per_emp_2021'] = master_df['prof_2021'] / master_df['emp_2021']
master_df['prof_per_emp_2024'] = master_df['prof_2024'] / master_df['emp_2024']

master_df['inno_per_10k_emp_2020'] = (master_df['inno_2020'] / master_df['emp_2021']) * 10000
master_df['inno_per_10k_emp_2024'] = (master_df['inno_2024'] / master_df['emp_2024']) * 10000

# --- НОРМУВАННЯ МЕТРИК ВІСІ X (Волонтерство) ---
master_df['vol_per_10k_emp_2021'] = (master_df['vol_2021'] / master_df['emp_2021']) * 10000
master_df['vol_per_10k_emp_2024'] = (master_df['vol_2024'] / master_df['emp_2024']) * 10000

print("Векторний простір для кластеризації успішно сформовано.")

# ==========================================
# 4. ЕКСПОРТ ПРОСТОРОВОЇ МАТРИЦІ
# ==========================================
print("Ініціалізація експорту даних...")

OUT_DIR = "data/analysis_ch_3"
if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

output_path = os.path.join(OUT_DIR, "master_spatial_cluster_dataset_mesolevel_3_2.csv")
master_df.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"Консолідовану просторову матрицю успішно експортовано до: {output_path}")