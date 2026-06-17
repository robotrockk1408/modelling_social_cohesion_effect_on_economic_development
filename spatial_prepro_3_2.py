import pandas as pd
import numpy as np
import os
import re
import warnings

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. КОНФІГУРАЦІЯ АРХІТЕКТУРИ ДАНИХ
# ---------------------------------------------------------
DATA_DIR = "data/raw_3_2/sem"
OUTPUT_FILE = "data/analysis_ch_3/spatial_panel_dataset_2016_2024.csv"
TARGET_YEARS = list(range(2016, 2025))

# Словники для мапінгу файлів до метрик
FILES_LONG = {
    'capital_investment.xlsx': 'capital_investment',
    'net_profit_firms.xlsx': 'net_profit_firms',
    'external_goods_trade_filtered.xlsx': 'external_goods_trade',
    'external_service_trade_filtered.xlsx': 'external_service_trade',
    'n_employed_firms.xlsx': 'n_employed_firms'
}

FILES_WIDE = {
    'share_employed_with_gov_help_among_unemployed_intern_displaced.xlsx': 'idp_empl_share',
    'n_receiving_free_jur_help.xlsx': 'n_receiving_free_jur_help',
    'share_violent_crime_calls.xlsx': 'crime_stress_share',
    'share_fam_receiving_fin_help_among_intern_displaced.xlsx': 'idp_poor_share'
}

FILE_CSV = {
    'unified_volunteer_hubs.csv': 'unified_volunteer_hubs'
}

# ---------------------------------------------------------
# 2. ФУНКЦІЇ ОЧИЩЕННЯ ТА ПАРСИНГУ З ДЕБАГГІНГОМ (ОНОВЛЕНО)
# ---------------------------------------------------------
# Еталонний фазовий простір (24 топологічні вузли)
VALID_REGIONS = {
    'Вінницька', 'Волинська', 'Дніпропетровська', 'Донецька', 'Житомирська',
    'Закарпатська', 'Запорізька', 'Івано-Франківська', 'Київська', 'Кіровоградська',
    'Луганська', 'Львівська', 'Миколаївська', 'Одеська', 'Полтавська', 'Рівненська',
    'Сумська', 'Тернопільська', 'Харківська', 'Херсонська', 'Хмельницька',
    'Черкаська', 'Чернівецька', 'Чернігівська'
}


def clean_numeric(val):
    if pd.isna(val): return np.nan
    val_str = str(val).strip().replace('\xa0', '').replace(' ', '')
    if val_str in ['...', '-', 'к', 'x', 'х', '']: return np.nan
    val_str = val_str.replace(',', '.')
    try:
        return float(val_str)
    except ValueError:
        return np.nan


def clean_region(name):
    """Жорсткий топологічний фільтр (Whitelist)"""
    if pd.isna(name): return np.nan
    n = str(name).strip().replace("'", "").replace("’", "")

    # 1. Злиття Києва в єдиний вузол
    if 'Київ' in n:
        return 'Київська'

    # 2. Очищення від зайвих слів
    n = re.sub(r'\s*область\s*', '', n, flags=re.IGNORECASE).strip()

    # 3. Перевірка за Білим списком. Усе інше (КАТОТТГ, примітки) -> NaN
    if n in VALID_REGIONS:
        return n
    return np.nan


def parse_long_format(filepath, value_col_name):
    print(f"\n[DEBUG] Парсинг LONG: {os.path.basename(filepath)}")
    try:
        df = pd.read_excel(filepath)
    except Exception as e:
        print(f"  [ERROR] Помилка читання файлу: {e}")
        return pd.DataFrame(columns=['Region', 'Year', value_col_name])

    # Суворий пошук стовпця регіону (пріоритет точним назвам)
    reg_col = None
    for exact_name in ['Територіальний розріз', 'Регіон']:
        if exact_name in df.columns:
            reg_col = exact_name
            break
    if not reg_col:  # Фолбек
        reg_col = next((c for c in df.columns if 'Територі' in str(c) or 'Регіон' in str(c)), None)

    # Суворий пошук року
    year_col = next((c for c in df.columns if str(c).strip().lower() in ['період', 'рік']), None)
    if not year_col:
        year_col = next((c for c in df.columns if 'Період' in str(c) and 'чність' not in str(c)), None)

    val_col = next((c for c in df.columns if 'Значення' in str(c)), None)

    print(f"  [Сонар] Знайдено -> Регіон: '{reg_col}', Рік: '{year_col}', Значення: '{val_col}'")

    if not all([reg_col, year_col, val_col]):
        print("  [ERROR] Критична помилка Сонару: не всі колонки ідентифіковано!")
        return pd.DataFrame(columns=['Region', 'Year', value_col_name])

    df = df[[reg_col, year_col, val_col]].copy()
    df.columns = ['Region', 'Year', value_col_name]

    # Застосування очищення (усе сміття перетвориться на NaN)
    df['Region'] = df['Region'].apply(clean_region)
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df[value_col_name] = df[value_col_name].apply(clean_numeric)

    # Відсікання сміття
    df_clean = df.dropna(subset=['Region', 'Year'])
    print(f"  [Метрика] Рядків до очищення: {len(df)} -> Після: {len(df_clean)}")
    return df_clean


def parse_wide_format(filepath, value_col_name):
    print(f"\n[DEBUG] Парсинг WIDE: {os.path.basename(filepath)}")
    try:
        df = pd.read_excel(filepath, header=None)
    except Exception as e:
        print(f"  [ERROR] Помилка читання файлу: {e}")
        return pd.DataFrame(columns=['Region', 'Year', value_col_name])

    year_row_idx = -1
    max_years_found = 0

    for idx, row in df.head(15).iterrows():
        years_found = sum(bool(re.match(r'^20[1-2][0-9]$', str(x).strip())) for x in row if pd.notna(x))
        if years_found > max_years_found:
            max_years_found = years_found
            year_row_idx = idx

    if year_row_idx == -1:
        print("  [ERROR] Сонар не знайшов рядок з роками!")
        return pd.DataFrame(columns=['Region', 'Year', value_col_name])

    print(f"  [Сонар] Шапку з роками знайдено на індексі {year_row_idx}")

    df.columns = df.iloc[year_row_idx]
    df = df.iloc[year_row_idx + 1:].reset_index(drop=True)
    reg_col = df.columns[0]

    valid_cols = [c for c in df.columns if re.match(r'^20[1-2][0-9]$', str(c).strip())]
    df = df[[reg_col] + valid_cols]

    df_melted = df.melt(id_vars=[reg_col], var_name='Year', value_name=value_col_name)
    df_melted.columns = ['Region', 'Year', value_col_name]

    df_melted['Region'] = df_melted['Region'].apply(clean_region)
    df_melted['Year'] = pd.to_numeric(df_melted['Year'])
    df_melted[value_col_name] = df_melted[value_col_name].apply(clean_numeric)

    df_clean = df_melted.dropna(subset=['Region', 'Year'])
    print(f"  [Метрика] Згенеровано {len(df_clean)} валідних записів після відсікання сміття")
    return df_clean


def parse_csv_format(filepath, value_col_name):
    print(f"\n[DEBUG] Парсинг CSV: {os.path.basename(filepath)}")
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"  [ERROR] Помилка читання файлу: {e}")
        return pd.DataFrame(columns=['Region', 'Year', value_col_name])

    if len(df.columns) >= 3:
        df.columns = ['Region', 'Year', value_col_name] + list(df.columns[3:])
        df = df[['Region', 'Year', value_col_name]]
    else:
        print("  [ERROR] Менше 3 колонок у CSV.")
        return pd.DataFrame(columns=['Region', 'Year', value_col_name])

    df['Region'] = df['Region'].apply(clean_region)
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df[value_col_name] = df[value_col_name].apply(clean_numeric)

    df_clean = df.dropna(subset=['Region', 'Year'])
    print(f"  [Метрика] Рядків до очищення: {len(df)} -> Після: {len(df_clean)}")
    return df_clean


# ---------------------------------------------------------
# 3. КОНСОЛІДАЦІЯ ТА АГРЕГАЦІЯ ФАЗОВОГО ПРОСТОРУ
# ---------------------------------------------------------
all_dfs = []

print("\n=== ЕТАП 1: ЗБІР ДАНИХ ===")
for file, col_name in FILES_LONG.items():
    all_dfs.append(parse_long_format(os.path.join(DATA_DIR, file), col_name))
for file, col_name in FILES_WIDE.items():
    all_dfs.append(parse_wide_format(os.path.join(DATA_DIR, file), col_name))
for file, col_name in FILE_CSV.items():
    all_dfs.append(parse_csv_format(os.path.join(DATA_DIR, file), col_name))

print("\n=== ЕТАП 2: ПОБУДОВА ТОПОЛОГІЧНОГО КАРКАСУ ===")
# Збираємо унікальні регіони (тепер тут будуть лише ідеально чисті 24 області)
valid_regions = set()
for d in all_dfs:
    valid_regions.update(d['Region'].dropna().unique())

valid_regions = sorted(list(valid_regions))
print(f"[Каркас] Ідентифіковано валідних вузлів: {len(valid_regions)}")
print(f"[Каркас] Вузли: {valid_regions}")

master_df = pd.DataFrame([(r, y) for r in valid_regions for y in TARGET_YEARS], columns=['Region', 'Year'])
master_df['Year'] = master_df['Year'].astype(int)
master_df['Region'] = master_df['Region'].astype(str)

print(f"[Каркас] Розмірність базової сітки: {master_df.shape} (Очікується {len(valid_regions) * len(TARGET_YEARS)})")

print("\n=== ЕТАП 3: ЗЛИТТЯ МАТРИЦЬ (LEFT JOIN) ===")
for i, df in enumerate(all_dfs):
    metric_name = df.columns[-1]

    df = df.dropna(subset=['Region', 'Year']).copy()
    df['Year'] = df['Year'].astype(int)
    df['Region'] = df['Region'].astype(str)

    df = df[df['Year'].isin(TARGET_YEARS)]

    df = df.groupby(['Region', 'Year'], as_index=False).agg({metric_name: 'sum'})

    master_df = pd.merge(master_df, df, on=['Region', 'Year'], how='left')
    missing_pct = master_df[metric_name].isna().mean() * 100
    print(f"  [Злиття] {metric_name:<20} | NaN у матриці: {missing_pct:.1f}%")

print("\n=== ЕТАП 4: АГРЕГАЦІЯ ===")
# Оскільки Київ вже агреговано на етапі clean_region, цей етап зараз є просто
# фінальним перегрупуванням на випадок дублікатів після злиття.
absolute_metrics = ['capital_investment', 'net_profit_firms', 'external_goods_trade',
                    'external_service_trade', 'n_employed_firms', 'n_receiving_free_jur_help',
                    'unified_volunteer_hubs']
percentage_metrics = ['idp_empl_share', 'crime_stress_share', 'idp_poor_share']

agg_dict = {col: 'sum' for col in absolute_metrics if col in master_df.columns}
agg_dict.update({col: 'mean' for col in percentage_metrics if col in master_df.columns})

master_df = master_df.groupby(['Region', 'Year'], as_index=False).agg(agg_dict)
print(f"  [Готово] Фінальна розмірність: {master_df.shape}")

# ---------------------------------------------------------
# 4. НОРМУВАННЯ МЕТРИК ТА ФОРМУВАННЯ ФІНАЛЬНОЇ ПАНЕЛІ
# ---------------------------------------------------------
# Запобіжник ділення на нуль
master_df['n_employed_firms'] = master_df['n_employed_firms'].replace(0, np.nan)

# Економічна стійкість (на 1 зайнятого)
master_df['capex_rel'] = master_df['capital_investment'] / master_df['n_employed_firms']
master_df['profit_rel'] = master_df['net_profit_firms'] / master_df['n_employed_firms']

# Торгівля: Об'єднання товарів і послуг
master_df['trade_rel'] = (master_df['external_goods_trade'].fillna(0) +
                          master_df['external_service_trade'].fillna(0)) / master_df['n_employed_firms']

# Інституційне перевантаження (на 1 зайнятого)
master_df['jur_help_rel'] = master_df['n_receiving_free_jur_help'] / master_df['n_employed_firms']

# Соціальна мобілізація (на 10 тис. зайнятих)
master_df['vol_rel'] = master_df['unified_volunteer_hubs'] / (master_df['n_employed_firms'] / 10000)

# Відкидаємо сирі абсолютні дані, залишаємо лише нормовані змінні для моделі
final_cols = ['Region', 'Year', 'capex_rel', 'profit_rel', 'trade_rel',
              'vol_rel', 'jur_help_rel', 'idp_empl_share', 'crime_stress_share', 'idp_poor_share']

final_panel = master_df[final_cols].sort_values(['Region', 'Year'])

# Збереження
final_panel.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Фазовий простір успішно згенеровано! Збережено у {OUTPUT_FILE}")
print(f"Розмірність матриці: {final_panel.shape} (Очікується 24 регіони * 9 років = 216)")
print(f"Кількість пропусків по змінних:\n{final_panel.isna().sum()}")