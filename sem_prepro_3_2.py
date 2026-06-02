import pandas as pd
import numpy as np
import os
import re
from functools import reduce

# ==========================================
# 1. НАЛАШТУВАННЯ ТА ШЛЯХИ
# ==========================================
DATA_DIR = "data/raw_3_2/sem"
OUTPUT_FILE = "sem_panel_dataset_2016_2024.csv"


# ==========================================
# 2. ФУНКЦІЯ СТАНДАРТИЗАЦІЇ РЕГІОНІВ
# ==========================================
def clean_region_name(name):
    if isinstance(name, (pd.Series, pd.DataFrame, list, np.ndarray)): return np.nan
    if pd.isna(name): return np.nan
    s = str(name).lower().strip()
    s = s.replace('область', '').replace('м.', '').replace('місто', '').strip()

    regions = {
        'вінн': 'Вінницька', 'волин': 'Волинська', 'дніп': 'Дніпропетровська',
        'доне': 'Донецька', 'жит': 'Житомирська', 'зак': 'Закарпатська',
        'зап': 'Запорізька', 'іван': 'Івано-Франківська', 'франк': 'Івано-Франківська',
        'кір': 'Кіровоградська', 'кроп': 'Кіровоградська', 'луг': 'Луганська',
        'льв': 'Львівська', 'мик': 'Миколаївська', 'оде': 'Одеська',
        'пол': 'Полтавська', 'рів': 'Рівненська', 'сум': 'Сумська',
        'тер': 'Тернопільська', 'хар': 'Харківська', 'хер': 'Херсонська',
        'хме': 'Хмельницька', 'черка': 'Черкаська', 'чернів': 'Чернівецька',
        'черніг': 'Чернігівська', 'київ': 'Київ та Київська область'
    }
    for key, val in regions.items():
        if key in s: return val
    return np.nan


# ==========================================
# 3. УНІВЕРСАЛЬНИЙ ПАРСЕР ДЕРЖСТАТУ
# ==========================================
def parse_derzhstat_universal(file_name, value_col_name, is_cpi=False):
    path = os.path.join(DATA_DIR, file_name)
    print(f"Обробка (Держстат): {file_name}")

    try:
        df_raw = pd.read_excel(path, header=None)
    except Exception as e:
        print(f"  [Помилка] Не вдалося прочитати файл {file_name}: {e}")
        return pd.DataFrame()

    # 1. Радар Регіонів (математичний пошук правильної колонки з назвами)
    max_valid = 0
    reg_col_idx = None
    region_masks = {}
    for col in df_raw.columns:
        cleaned = df_raw[col].apply(clean_region_name)
        valid_count = cleaned.notna().sum()
        region_masks[col] = cleaned
        if valid_count > max_valid:
            max_valid = valid_count
            reg_col_idx = col

    if reg_col_idx is None or max_valid < 5:
        print(f"  [Помилка] Не знайдено стовпця з назвами регіонів у {file_name}")
        return pd.DataFrame()

    df_raw['Region_Cleaned'] = region_masks[reg_col_idx]
    data_start_row = df_raw['Region_Cleaned'].notna().idxmax()

    # 2. Інтелектуальний пошук шапки
    best_header_idx = max(0, data_start_row - 1)
    max_score = -1
    for i in range(max(0, data_start_row - 5), data_start_row + 1):
        if i < 0 or i >= len(df_raw): continue
        row_str = " ".join(df_raw.iloc[i].astype(str).str.lower().tolist())
        score = 0
        for kw in ['регіон', 'область', 'територ', 'період', 'рік', 'показник', 'значення', 'value']:
            if kw in row_str: score += 2
        score += len(re.findall(r'20[1-2]\d', row_str))

        if score > max_score:
            max_score = score
            best_header_idx = i

    raw_cols = [str(x).strip() for x in df_raw.iloc[best_header_idx]]

    # Дедублікація шапки
    new_cols = []
    seen = set()
    for c in raw_cols:
        new_c = c
        counter = 1
        while new_c in seen:
            new_c = f"{c}_{counter}"
            counter += 1
        seen.add(new_c)
        new_cols.append(new_c)

    # Присвоюємо шапку і відкидаємо верхні зайві рядки
    df_raw.columns = new_cols
    df_data = df_raw.iloc[best_header_idx + 1:].copy()

    # Відновлюємо колонку з ідеальними регіонами
    df_data['Region'] = region_masks[reg_col_idx].iloc[best_header_idx + 1:]
    df_data = df_data.dropna(subset=['Region']).copy()

    # 3. Визначаємо формат та знаходимо колонки Року/Значення
    year_col = None
    for c in df_data.columns:
        if c == 'Region': continue
        if 'період' in c.lower() or 'рік' in c.lower() or 'year' in c.lower():
            year_col = c
            break

    val_col = None
    for c in df_data.columns:
        if c == 'Region': continue
        if 'значення' in c.lower() or 'value' in c.lower():
            val_col = c
            break

    # --- СЦЕНАРІЙ А: ДОВГИЙ ФОРМАТ (є Період і Значення) ---
    if year_col and val_col:
        df_out = df_data[['Region', year_col, val_col]].rename(
            columns={year_col: 'Year', val_col: value_col_name}
        ).copy()

        # Фільтрація для ІСЦ (Тільки Оренда, Освіта, Медицина)
        if is_cpi:
            type_col = None
            for c in df_data.columns:
                if 'тип товарів' in c.lower() or 'товар' in c.lower():
                    type_col = c
                    break
            if type_col:
                mask = df_data[type_col].astype(str).str.contains('Освіта|Охорона здоров|Оренда', case=False, na=False)
                df_out = df_out[mask].copy()

        df_out['Year_Str'] = df_out['Year'].astype(str).str.strip().str.replace('.0', '', regex=False)
        is_pure_year = df_out['Year_Str'].str.fullmatch(r'^20[1-2]\d(\s*рік)?$', case=False)

        # Безпечна конвертація років і місяців
        if is_cpi and not is_pure_year.any():
            df_out['Year'] = pd.to_numeric(df_out['Year_Str'].str[:4], errors='coerce')
        else:
            df_out = df_out[is_pure_year].copy()
            df_out['Year'] = pd.to_numeric(df_out['Year_Str'].str[:4], errors='coerce')

        df_out = df_out.dropna(subset=['Year'])
        df_out['Year'] = df_out['Year'].astype(int)

        df_out[value_col_name] = pd.to_numeric(
            df_out[value_col_name].astype(str).replace(['...', '-', 'к', ' ', 'nan', 'NaN'], np.nan)
            .str.replace(r'\s+', '', regex=True).str.replace(',', '.'),
            errors='coerce'
        )

        if is_cpi:
            return df_out.groupby(['Region', 'Year'])[value_col_name].mean().reset_index()
        else:
            return df_out.groupby(['Region', 'Year'])[value_col_name].sum().reset_index()

    # --- СЦЕНАРІЙ Б: ШИРОКИЙ ФОРМАТ (Роки у стовпцях) ---
    else:
        year_mapping = {}
        for col in df_data.columns:
            val = str(col).strip().replace('.0', '')
            if len(val) >= 4 and val[:4].isdigit() and val.startswith('20'):
                year_mapping[col] = int(val[:4])

        if not year_mapping:
            print(f"  [Помилка] Не знайдено колонок років або 'Період' у {file_name}")
            return pd.DataFrame()

        cols_to_keep = ['Region'] + list(year_mapping.keys())
        df_out = df_data[cols_to_keep].rename(columns=year_mapping)
        df_out = df_out.melt(id_vars='Region', var_name='Year', value_name=value_col_name)

        df_out[value_col_name] = pd.to_numeric(
            df_out[value_col_name].astype(str).replace(['...', '-', 'к', ' ', 'nan', 'NaN'], np.nan)
            .str.replace(r'\s+', '', regex=True).str.replace(',', '.'),
            errors='coerce'
        )

        return df_out.dropna(subset=['Year']).groupby(['Region', 'Year'])[value_col_name].sum().reset_index()


def parse_screen(file_name, value_col_name, is_csv=False):
    """Розумний парсер для скрін-формату"""
    path = os.path.join(DATA_DIR, file_name)
    print(f"Обробка (Скрін-формат): {file_name}")

    if is_csv:
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    new_cols = []
    seen = set()
    for c in df.columns:
        new_c = str(c).strip()
        counter = 1
        while new_c in seen:
            new_c = f"{str(c).strip()}_{counter}"
            counter += 1
        seen.add(new_c)
        new_cols.append(new_c)
    df.columns = new_cols

    region_col = None
    for c in df.columns:
        c_str = str(c).lower()
        if 'регіон' in c_str or 'область' in c_str or 'region' in c_str:
            region_col = c
            break

    if not region_col:
        for c in df.columns:
            if df[c].dtype == object and '№' not in str(c):
                region_col = c
                break

    df['Region'] = df[region_col].apply(clean_region_name)
    df = df.dropna(subset=['Region'])

    year_cols = []
    for c in df.columns:
        c_str = str(c).strip()
        if len(c_str) >= 4 and c_str[:4].isdigit() and c_str.startswith('20'):
            year_cols.append(c)

    if year_cols:
        df_melted = df.melt(id_vars='Region', value_vars=year_cols, var_name='Year', value_name=value_col_name)
        df_melted['Year'] = df_melted['Year'].astype(str).str.extract(r'(20\d{2})')[0]
        df_melted = df_melted.dropna(subset=['Year'])
        df_melted['Year'] = df_melted['Year'].astype(int)

        if df_melted[value_col_name].dtype == object:
            df_melted[value_col_name] = df_melted[value_col_name].astype(str).str.replace(' ', '').str.replace(',', '.')

        df_melted[value_col_name] = pd.to_numeric(df_melted[value_col_name], errors='coerce')
        return df_melted.groupby(['Region', 'Year'])[value_col_name].sum().reset_index()

    else:
        year_col = None
        for c in df.columns:
            if 'рік' in str(c).lower() or 'year' in str(c).lower() or 'період' in str(c).lower():
                year_col = c
                break

        if year_col:
            val_cols = [c for c in df.columns if c not in [region_col, year_col, 'Region']]
            actual_val_col = val_cols[-1]

            df = df.rename(columns={year_col: 'Year', actual_val_col: value_col_name})

            df['Year'] = df['Year'].astype(str).str.extract(r'(20\d{2})')[0]
            df = df.dropna(subset=['Year'])
            df['Year'] = df['Year'].astype(int)

            if df[value_col_name].dtype == object:
                df[value_col_name] = df[value_col_name].astype(str).str.replace(' ', '').str.replace(',', '.')

            df[value_col_name] = pd.to_numeric(df[value_col_name], errors='coerce')
            return df.groupby(['Region', 'Year'])[value_col_name].sum().reset_index()
        else:
            raise ValueError(f"Помилка: Не знайдено ані колонок-років, ані колонки 'Рік' у файлі {file_name}")


# ==========================================
# 4. ЗАВАНТАЖЕННЯ ДАНИХ
# ==========================================
dataframes = []

dataframes.append(parse_derzhstat_universal("n_employed_firms.xlsx", "n_employed"))
dataframes.append(parse_derzhstat_universal("capital_investment.xlsx", "capital_investment"))
dataframes.append(parse_derzhstat_universal("net_profit_firms.xlsx", "profit"))
dataframes.append(parse_derzhstat_universal("external_goods_trade_filtered.xlsx", "goods_trade"))
dataframes.append(parse_derzhstat_universal("external_service_trade_filtered.xlsx", "service_trade"))
dataframes.append(parse_derzhstat_universal("science_innovation.xlsx", "rnd"))
dataframes.append(parse_derzhstat_universal("price_consumer_goods.xlsx", "cpi", is_cpi=True))

dataframes.append(parse_screen("unified_volunteer_hubs.csv", "volunteers", is_csv=True))
dataframes.append(parse_screen("share_employed_with_gov_help_among_unemployed_intern_displaced.xlsx", "idp_empl_share"))
dataframes.append(parse_screen("n_receiving_free_jur_help.xlsx", "legal_aid"))
dataframes.append(parse_screen("share_violent_crime_calls.xlsx", "violence_share"))
dataframes.append(parse_screen("share_fam_receiving_fin_help_among_intern_displaced.xlsx", "idp_poor_share"))

# ==========================================
# 5. ОБ'ЄДНАННЯ (MERGE) ТА ФІЛЬТРАЦІЯ
# ==========================================
print("\nЗлиття таблиць у єдину панель...")

valid_dataframes = []
for idx, d in enumerate(dataframes):
    if not d.empty:
        d['Region'] = d['Region'].astype(str)
        d['Year'] = d['Year'].astype(int)
        valid_dataframes.append(d)
    else:
        print(f"[Увага] Датафрейм під індексом {idx} виявився порожнім.")

panel = reduce(lambda left, right: pd.merge(left, right, on=['Region', 'Year'], how='outer'), valid_dataframes)
panel = panel[(panel['Year'] >= 2016) & (panel['Year'] <= 2024)].copy()

# ==========================================
# 6. ФІЧА-ІНЖИНІРИНГ (СПЕЦИФІКАЦІЯ SEM)
# ==========================================
print("Розрахунок відносних показників та лагів...")

if 'n_employed' not in panel.columns:
    print("[Критична Помилка] Колонку 'n_employed' не знайдено, перевірте файл n_employed_firms.xlsx")
    exit()

panel['n_employed'] = panel['n_employed'].replace(0, np.nan)

if 'capital_investment' in panel.columns:
    panel['capex_rel'] = panel['capital_investment'] / panel['n_employed']
else:
    panel['capex_rel'] = np.nan

if 'profit' in panel.columns:
    panel['profit_rel'] = panel['profit'] / panel['n_employed']
else:
    panel['profit_rel'] = np.nan

goods = panel['goods_trade'].fillna(0) if 'goods_trade' in panel.columns else 0
services = panel['service_trade'].fillna(0) if 'service_trade' in panel.columns else 0
panel['trade_rel'] = (goods + services) / panel['n_employed']

if 'rnd' in panel.columns:
    panel['rnd_rel'] = panel['rnd'] / panel['n_employed']
else:
    panel['rnd_rel'] = np.nan

if 'volunteers' in panel.columns:
    panel['vol_rel'] = (panel['volunteers'] / panel['n_employed']) * 10000
else:
    panel['vol_rel'] = np.nan

if 'legal_aid' in panel.columns:
    panel['legal_aid_rel'] = (panel['legal_aid'] / panel['n_employed']) * 10000
else:
    panel['legal_aid_rel'] = np.nan

panel['Shock_2022'] = (panel['Year'] >= 2022).astype(int)

panel = panel.sort_values(by=['Region', 'Year'])

vars_to_lag = [v for v in
               ['capex_rel', 'profit_rel', 'trade_rel', 'rnd_rel', 'vol_rel', 'idp_empl_share', 'legal_aid_rel'] if
               v in panel.columns]

for var in vars_to_lag:
    panel[f'{var}_lag'] = panel.groupby('Region')[var].shift(1)

# ==========================================
# 7. ФІНАЛІЗАЦІЯ
# ==========================================
panel = panel.dropna(subset=['n_employed'])
panel = panel.sort_values(['Region', 'Year']).reset_index(drop=True)

panel.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
print(f"\nГотово! Датасет збережено як '{OUTPUT_FILE}'.")