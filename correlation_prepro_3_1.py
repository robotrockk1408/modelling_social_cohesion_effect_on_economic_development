import pandas as pd
import glob
import os
import re
from functools import reduce # Потрібно для масового злиття таблиць

# =================================================================
# CPI
# =================================================================
# Налаштування шляхів до файлів
folder_path = "data/raw_3_1"
file_old_history = os.path.join(folder_path, "CPI_2005_2011_history.xlsx")
file_new_history = os.path.join(folder_path, "CPI2025_Results_Historical.xlsx")

panel_data = []

# 1. Обробка старого Excel файлу (2005-2011)
print("Обробка CPI_2005_2011_history.xlsx...")
try:
    df_old = pd.read_excel(file_old_history)

    # Фільтруємо Україну (про всяк випадок, навіть якщо в файлі вже тільки вона)
    ukr_old = df_old[df_old['country'].astype(str).str.contains('Ukraine', case=False, na=False)].copy()

    # Залишаємо лише базові колонки
    ukr_old = ukr_old[['country', 'year', 'score']]

    panel_data.append(ukr_old)
except Exception as e:
    print(f"Помилка читання старого файлу: {e}")

# 2. Обробка нового Excel файлу (2012-2025)
print("Обробка CPI2025_Results_Historical.xlsx...")
try:
    df_new = pd.read_excel(file_new_history)

    # Фільтруємо Україну по колонці 'Country'
    ukr_new = df_new[df_new['Country'].astype(str).str.contains('Ukraine', case=False, na=False)].copy()

    # Залишаємо потрібні колонки та перейменовуємо їх для злиття зі старими даними
    ukr_new = ukr_new[['Country', 'Year', 'CPI score']]
    ukr_new.columns = ['country', 'year', 'score']

    panel_data.append(ukr_new)
except Exception as e:
    print(f"Помилка читання нового файлу: {e}")

# 3. Фінальне злиття та очищення
if panel_data:
    final_df = pd.concat(panel_data, ignore_index=True)

    # Сортуємо за роком від найстарішого до найновішого
    final_df = final_df.sort_values(by='year').reset_index(drop=True)

    # Нормалізація шкали (приведення старих 0-10 до нових 0-100)
    final_df.loc[final_df['year'] <= 2011, 'score'] = final_df['score'] * 10
    final_df.rename(columns={'score': 'cpi_score'}, inplace=True)

    print("\nГотово! Панельні дані по Україні (CPI 2005-2025):")
    print(final_df)

    # Збереження результату у форматі CSV для подальшого аналізу
    output_path = os.path.join(folder_path, "Ukraine_CPI_Panel_2005_2025.csv")
    # final_df.to_csv(output_path, index=False)
    # print(f"\nФайл збережено: {output_path}")
else:
    print("Дані не знайдено або сталася помилка.")

# =================================================================
### FSI #######
# =================================================================

#Припускається, що cpi_df у вас вже створено на попередньому етапі
cpi_df = final_df.copy()

# Налаштування шляху до файлів FSI
folder_path = "data/raw_3_1"
# ШУКАЄМО СУВОРО ФАЙЛИ .xlsx
fsi_files = glob.glob(os.path.join(folder_path, "fsi-*.xlsx"))

print("\n" + "=" * 50)
print(f"Обробка файлів FSI... Знайдено файлів: {len(fsi_files)}")
print("=" * 50)

fsi_data = []

for file in fsi_files:
    filename = os.path.basename(file)

    # ВИТЯГУЄМО РІК ІЗ НАЗВИ ФАЙЛУ (наприклад, fsi-2006.xlsx -> 2006)
    match = re.search(r'(20\d{2})', filename)
    if not match:
        print(f"Пропущено (немає року в назві): {filename}")
        continue
    file_year = int(match.group(1))

    try:
        # Читаємо Excel файл
        df = pd.read_excel(file)

        # ЖОРСТКЕ ОЧИЩЕННЯ НАЗВ КОЛОНОК (приводимо до нижнього регістру, видаляємо зайві пробіли)
        df.columns = df.columns.astype(str).str.lower().str.strip()
        df.columns = df.columns.str.replace(r'\s+', ' ', regex=True)

        # Фільтруємо Україну
        if 'country' in df.columns:
            ukr_df = df[df['country'].str.contains('Ukraine', case=False, na=False)].copy()
        else:
            print(f"Пропущено {filename}: відсутня колонка 'country'")
            continue

        if not ukr_df.empty:
            # ПРИМУСОВО ЗАПИСУЄМО РІК
            ukr_df['year'] = file_year

            # Мапінг для перейменування (ключі - те, як вони виглядають після очищення)
            rename_map = {
                'total': 'fsi_score',
                'c1: security apparatus': 'fsi_c1_Security Apparatus',
                'c2: factionalized elites': 'fsi_c2_Factionalized Elites',
                'c3: group grievance': 'fsi_c3_Group Grievance'
            }

            ukr_df = ukr_df.rename(columns=rename_map)

            # Залишаємо лише потрібні колонки
            cols_to_keep = [
                'country', 'year', 'fsi_score',
                'fsi_c1_Security Apparatus', 'fsi_c2_Factionalized Elites', 'fsi_c3_Group Grievance'
            ]

            # Захист: залишаємо лише ті колонки, які реально знайшлися в датафреймі
            existing_cols = [col for col in cols_to_keep if col in ukr_df.columns]
            ukr_df = ukr_df[existing_cols]

            fsi_data.append(ukr_df)

    except Exception as e:
        print(f"Помилка читання {filename}: {e}")

# =================================================================
# ЗБІРКА ТА ЗЛИТТЯ ДАТАФРЕЙМІВ CPI i FSI
# =================================================================
if fsi_data:
    # 1. Формуємо єдиний датафрейм FSI
    fsi_df = pd.concat(fsi_data, ignore_index=True)

    # Приводимо рік до безпечного цілочисельного формату Int64 (розуміє порожні значення <NA>)
    fsi_df['year'] = pd.to_numeric(fsi_df['year'], errors='coerce').astype('Int64')

    # Сортуємо та виводимо
    fsi_df = fsi_df.sort_values(by='year').reset_index(drop=True)
    print("\nДАТАФРЕЙМ FSI (Fragile States Index):")
    print(fsi_df)

    # 2. ЗЛИТТЯ З CPI
    # Підготовлюємо CPI (типізація року)
    cpi_df['year'] = pd.to_numeric(cpi_df['year'], errors='coerce').astype('Int64')

    # Об'єднуємо (how='outer' збереже всі роки з обох баз, навіть якщо вони не перетинаються)
    master_df = pd.merge(fsi_df, cpi_df, on=['country', 'year'], how='outer')
    master_df = master_df.sort_values(by='year').reset_index(drop=True)

    print("\n" + "=" * 50)
    print("ОБ'ЄДНАНИЙ ДАТАФРЕЙМ (FSI + CPI):")
    print("=" * 50)
    print(master_df)

else:
    print(f"\n[ПОМИЛКА] Дані FSI не зібрано. Перевірте, чи є файли .xlsx у папці {folder_path}")

# Припускаємо, що у вас вже є master_df з попереднього кроку
# folder_path = "data/raw_3_1"

print("\n" + "=" * 50)
print("РОЗШИРЕННЯ ДАТАФРЕЙМУ: ОБРОБКА ДОДАТКОВИХ ІНДЕКСІВ")
print("=" * 50)

# Список для зберігання всіх успішно оброблених датафреймів
# Починаємо з нашого вже існуючого master_df
dataframes_to_merge = [master_df]


# Допоміжна функція для стандартизації року
def clean_year_col(df):
    df['year'] = pd.to_numeric(df['year'], errors='coerce').astype('Int64')
    return df

# =================================================================
# Допоміжна функція для інтерполяції
# =================================================================
def fill_missing_years(df, score_col):
    """
    Створює безперервний ряд років від мінімального до максимального
    і заповнює пропуски лінійною інтерполяцією.
    """
    df['year'] = df['year'].astype(int)
    df = df.sort_values('year')

    # Створюємо повний фрейм з усіма роками (без пропусків)
    min_year, max_year = df['year'].min(), df['year'].max()
    all_years = pd.DataFrame({'year': range(min_year, max_year + 1)})

    # Зливаємо (робочі роки залишаться, для пропущених з'явиться NaN)
    df_full = pd.merge(all_years, df, on='year', how='left')

    # Магія Pandas: лінійна інтерполяція заповнює NaN середніми значеннями
    df_full[score_col] = df_full[score_col].interpolate(method='linear')

    # Відновлюємо назву країни для нових згенерованих рядків
    df_full['country'] = 'Ukraine'

    return df_full

# =================================================================
# 1. Index of Economic Freedom (Heritage)
# =================================================================
try:
    print("Обробка: heritage-index-of-economic-freedom...")
    df_ef = pd.read_csv(os.path.join(folder_path, "heritage-index-of-economic-freedom-2026-05-04_0138.csv"))
    df_ef = df_ef[df_ef['Country'] == 'Ukraine'].copy()
    df_ef = df_ef[['Country', 'Index Year', 'Overall Score']]
    df_ef.columns = ['country', 'year', 'ef_score']
    df_ef['ef_score'] = pd.to_numeric(df_ef['ef_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_ef))
except Exception as e:
    print(f"Помилка Heritage EF: {e}")

# =================================================================
# 2. Human Development Index (HDR)
# =================================================================
try:
    print("Обробка: hdr-data...")
    df_hdr = pd.read_excel(os.path.join(folder_path, "hdr-data.xlsx"))

    # Бронебійна фільтрація (ігнорує великі/маленькі літери та шукає частковий збіг)
    mask_country = df_hdr['country'].astype(str).str.contains('Ukraine', case=False, na=False)
    mask_indicator = df_hdr['indicator'].astype(str).str.contains('hdi|human development', case=False, na=False)

    df_hdr = df_hdr[mask_country & mask_indicator].copy()

    # Якщо все одно порожньо, додамо рядок для дебагінгу
    if df_hdr.empty:
        print("Діагностика! Доступні індикатори для України:")
        # Виводимо всі унікальні індикатори, які взагалі є для України в цьому файлі
        ukr_all = df_hdr[df_hdr['country'].astype(str).str.contains('Ukraine', case=False, na=False)]
        print(ukr_all['indicator'].unique())
    else:
        df_hdr = df_hdr[['country', 'year', 'value']]
        df_hdr.columns = ['country', 'year', 'hdi_score']
        df_hdr['hdi_score'] = pd.to_numeric(df_hdr['hdi_score'], errors='coerce')
        print(df_hdr.head())  # Показуємо перші 5 рядків замість усього датафрейму
        dataframes_to_merge.append(clean_year_col(df_hdr))

except Exception as e:
    print(f"Помилка HDR (HDI): {e}")
# =================================================================
# 3. EGDI (E-Government Development Index) - ШИРОКИЙ ФОРМАТ
# =================================================================
try:
    print("Обробка: EGDI...")
    df_egdi = pd.read_csv(os.path.join(folder_path, "EGDI.csv"))
    df_egdi = df_egdi[df_egdi['REF_AREA_LABEL'].str.contains('Ukraine', case=False, na=False)]
    df_egdi = df_egdi[df_egdi['INDICATOR_LABEL'].str.contains('E-Government Development Index', case=False, na=False)]

    year_cols = [col for col in df_egdi.columns if str(col).isdigit()]

    df_egdi_long = df_egdi.melt(id_vars=['REF_AREA_LABEL'], value_vars=year_cols,
                                var_name='year', value_name='egdi_score')
    df_egdi_long = df_egdi_long.rename(columns={'REF_AREA_LABEL': 'country'})
    df_egdi_long['egdi_score'] = pd.to_numeric(df_egdi_long['egdi_score'], errors='coerce')

    # Відкидаємо порожні значення (ті роки, де ООН взагалі не публікувало звіт)
    df_egdi_long = df_egdi_long.dropna(subset=['egdi_score'])

    # ЗАСТОСОВУЄМО ІНТЕРПОЛЯЦІЮ
    df_egdi_interpolated = fill_missing_years(df_egdi_long, 'egdi_score')

    dataframes_to_merge.append(clean_year_col(df_egdi_interpolated))
    print("EGDI інтерпольовано успішно.")
except Exception as e:
    print(f"Помилка EGDI: {e}")

# =================================================================
# 4. E-Participation Index (EGOV DATA history)
# =================================================================
try:
    print("Обробка: EGOV_DATA_history...")
    df_egov = pd.read_csv(os.path.join(folder_path, "EGOV_DATA_history.csv"))
    df_egov = df_egov[df_egov['Country Name'] == 'Ukraine'].copy()

    df_egov = df_egov[['Country Name', 'Survey Year', 'E-Participation Index']]
    df_egov.columns = ['country', 'year', 'epart_score']
    df_egov['epart_score'] = pd.to_numeric(df_egov['epart_score'], errors='coerce')

    df_egov = df_egov.dropna(subset=['epart_score'])

    # ЗАСТОСОВУЄМО ІНТЕРПОЛЯЦІЮ
    df_egov_interpolated = fill_missing_years(df_egov, 'epart_score')

    dataframes_to_merge.append(clean_year_col(df_egov_interpolated))
    print("E-Participation інтерпольовано успішно.")
except Exception as e:
    print(f"Помилка EGOV (E-Participation): {e}")
# =================================================================
# 5. Democracy Index - ШИРОКИЙ ФОРМАТ
# =================================================================
try:
    print("Обробка: Democracy_index...")
    df_dem = pd.read_csv(os.path.join(folder_path, "Democracy_index.csv"))
    # Знаходимо рядок, де згадується Україна
    ukr_mask = df_dem.apply(lambda row: row.astype(str).str.contains('Ukraine', case=False).any(), axis=1)
    df_dem = df_dem[ukr_mask]

    year_cols = [col for col in df_dem.columns if str(col).isdigit()]
    df_dem_long = df_dem.melt(id_vars=[df_dem.columns[0]], value_vars=year_cols,
                              var_name='year', value_name='democracy_score')
    df_dem_long['country'] = 'Ukraine'
    df_dem_long = df_dem_long[['country', 'year', 'democracy_score']]
    df_dem_long['democracy_score'] = pd.to_numeric(df_dem_long['democracy_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_dem_long))
except Exception as e:
    print(f"Помилка Democracy Index: {e}")

# =================================================================
# 6. Global Innovation Index Ukraine
# =================================================================
try:
    print("Обробка: Global Innovation Index Ukraine...")
    df_gii = pd.read_excel(os.path.join(folder_path, "Global Innovation Index Ukraine.xlsx"))
    df_gii['country'] = 'Ukraine'
    df_gii = df_gii[['country', 'Year', 'Score']]
    df_gii.columns = ['country', 'year', 'gii_score']
    df_gii['gii_score'] = pd.to_numeric(df_gii['gii_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_gii))
except Exception as e:
    print(f"Помилка GII: {e}")

# =================================================================
# 7. Doing Business - ШИРОКИЙ ФОРМАТ ЗІ СКЛАДНИМИ РОКАМИ
# =================================================================
try:
    print("Обробка: Doing Business...")
    df_db = pd.read_excel(os.path.join(folder_path, "P_Data_Extract_From_Doing_Business_work.xlsx"))
    df_db = df_db[df_db['Country Name'] == 'Ukraine']

    # Шукаємо колонки, які містять роки у форматі "2007 [YR2007]"
    year_cols = [col for col in df_db.columns if '[YR' in str(col)]
    df_db_long = df_db.melt(id_vars=['Country Name'], value_vars=year_cols,
                            var_name='raw_year', value_name='db_score')

    # Витягуємо чисті 4 цифри року за допомогою регулярного виразу
    df_db_long['year'] = df_db_long['raw_year'].astype(str).str.extract(r'(\d{4})')
    df_db_long = df_db_long.rename(columns={'Country Name': 'country'})
    df_db_long = df_db_long[['country', 'year', 'db_score']]

    # Перетворюємо значення ".." на NaN
    df_db_long['db_score'] = pd.to_numeric(df_db_long['db_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_db_long))
except Exception as e:
    print(f"Помилка Doing Business: {e}")


# =================================================================
# 8 & 9. Global Competitiveness Index (2007 та 2017) - ШИРОКІ ФОРМАТИ
# =================================================================
# Словник мапінгу для задачі 6 (дозволяє звести старі та нові назви в єдині колонки)
gci_mapping = {
    'Cooperation in labor-employer relations, 1-7 (best)': 'gci_lab_empl_coop',
    'GCI 4.0: Cooperation in labour-employer relations (1-7)': 'gci_lab_empl_coop',
    'Global Competitiveness Index': 'gci_index',
    'GCI 4.0: Global Competitiveness Index 4.0': 'gci_index',
    '1st pillar: Institutions': 'gci_inst',
    'GCI 4.0: 1st pillar: Institutions': 'gci_inst',
    '5th pillar: Higher education and training': 'gci_ed',
    'GCI 4.0: 6th pillar: Skills': 'gci_ed',
    '7th pillar: Labor market efficiency': 'gci_lab_market',
    'GCI 4.0: 8th pillar: Labor market': 'gci_lab_market'
}

# =================================================================
# ЗАДАЧІ 1, 2, 3, 4: Обробка файлу GCI_2007
# =================================================================

# 1. Стягнути дані з GCI_2007
df_2007 = pd.read_csv(os.path.join(folder_path, "GCI_2007.csv"))

# 2. Відфільтрувати записи для України
df_2007 = df_2007[df_2007['REF_AREA_LABEL'].str.contains('Ukraine', case=False, na=False)]

# 3. Обрати цільові індикатори та юніти вимірювання
indicators_2007 = [
    'Cooperation in labor-employer relations, 1-7 (best)',
    'Global Competitiveness Index',
    '1st pillar: Institutions',
    '5th pillar: Higher education and training',
    '7th pillar: Labor market efficiency'
]
units_2007 = ['1-7 scale', 'Index']

# Застосовуємо фільтри (залишаємо лише те, що є в списках)
df_2007 = df_2007[df_2007['INDICATOR_LABEL'].isin(indicators_2007)]
df_2007 = df_2007[df_2007['UNIT_MEASURE_LABEL'].isin(units_2007)]

# Перетворюємо роки (з колонок у рядки) за допомогою melt
year_cols_07 = [col for col in df_2007.columns if str(col).isdigit()]
df_2007_long = df_2007.melt(id_vars=['INDICATOR_LABEL'], value_vars=year_cols_07,
                            var_name='year', value_name='raw_score')

df_2007_long['year'] = pd.to_numeric(df_2007_long['year']).astype(int)
df_2007_long['raw_score'] = pd.to_numeric(df_2007_long['raw_score'], errors='coerce')

# 4. Нормалізувати обрані змінні в шкалу 0-100
# Оскільки всі обрані змінні у 2007 році вимірюються за шкалою 1-7, формула одна: ((x - 1) / 6) * 100
df_2007_long['norm_score'] = ((df_2007_long['raw_score'] - 1) / 6) * 100

# Застосовуємо мапінг назв
df_2007_long['mapped_name'] = df_2007_long['INDICATOR_LABEL'].map(gci_mapping)
# Відкидаємо пусті значення, залишаємо лише потрібні колонки
df_2007_clean = df_2007_long[['year', 'mapped_name', 'norm_score']].dropna(subset=['norm_score'])


# =================================================================
# ЗАДАЧІ 1, 2, 5: Обробка файлу GCI_2017
# =================================================================

# 1. Стягнути дані з GCI_2017
df_2017 = pd.read_csv(os.path.join(folder_path, "GCI_2017.csv"))

# 2. Відфільтрувати записи для України
df_2017 = df_2017[df_2017['REF_AREA_LABEL'].str.contains('Ukraine', case=False, na=False)]

# 5. Обрати індикатори GCI 4.0 та юніти за 2018-2019 роки
indicators_2017 = [
    'GCI 4.0: Cooperation in labour-employer relations (1-7)',
    'GCI 4.0: Global Competitiveness Index 4.0',
    'GCI 4.0: 1st pillar: Institutions',
    'GCI 4.0: 6th pillar: Skills',
    'GCI 4.0: 8th pillar: Labor market'
]
units_2017 = ['Score', '0-100 scale']

# Застосовуємо фільтри
df_2017 = df_2017[df_2017['INDICATOR_LABEL'].isin(indicators_2017)]
df_2017 = df_2017[df_2017['UNIT_MEASURE_LABEL'].isin(units_2017)]

# Перетворюємо у довгий формат
year_cols_17 = [col for col in df_2017.columns if str(col).isdigit()]
df_2017_long = df_2017.melt(id_vars=['INDICATOR_LABEL'], value_vars=year_cols_17,
                            var_name='year', value_name='raw_score')

df_2017_long['year'] = pd.to_numeric(df_2017_long['year']).astype(int)
df_2017_long['raw_score'] = pd.to_numeric(df_2017_long['raw_score'], errors='coerce')

# Фільтруємо ТІЛЬКИ 2018 і 2019 роки
df_2017_long = df_2017_long[df_2017_long['year'].isin([2018, 2019])]

df_2017_long['norm_score'] = df_2017_long['raw_score']

# Застосовуємо мапінг назв
df_2017_long['mapped_name'] = df_2017_long['INDICATOR_LABEL'].map(gci_mapping)
df_2017_clean = df_2017_long[['year', 'mapped_name', 'norm_score']].dropna(subset=['norm_score'])


# =================================================================
# ЗАДАЧА 6: Об'єднати індикатори в один панельний датафрейм `gci`
# =================================================================

# Зшиваємо рядки з обох періодів (2007-2017 та 2018-2019)
gci_combined = pd.concat([df_2007_clean, df_2017_clean], ignore_index=True)

# Розгортаємо у фінальний широкий датафрейм (pivot_table)
# Роки стають рядками, а змаплені імена індикаторів - колонками
gci = gci_combined.pivot_table(
    index='year',
    columns='mapped_name',
    values='norm_score'
).reset_index()

# Додаємо колонку 'country' на перше місце для формату панельних даних
gci.insert(0, 'country', 'Ukraine')
dataframes_to_merge.append(clean_year_col(gci))

# =================================================================
# 10. Gini Index - ШИРОКИЙ ФОРМАТ (Стандарт Світового банку)
# =================================================================
try:
    print("Обробка: gini_index...")
    file_path = os.path.join(folder_path, "gini_index_3.csv")

    # Читаємо файл, одразу пропускаючи перші 4 рядки з метаданими
    df_gini = pd.read_csv(file_path, skiprows=4)

    # Легке очищення заголовків: переводимо в нижній регістр
    df_gini.columns = df_gini.columns.astype(str).str.lower().str.strip()

    # Визначаємо колонку з країною
    country_col = 'country name' if 'country name' in df_gini.columns else 'country'

    # Фільтруємо Україну
    df_gini = df_gini[df_gini[country_col].astype(str).str.contains('Ukraine', case=False, na=False)]

    # Знаходимо всі колонки, які є роками (складаються лише з цифр)
    year_cols = [col for col in df_gini.columns if str(col).isdigit()]

    # Розгортаємо широку таблицю у довгий панельний формат
    df_gini_long = df_gini.melt(id_vars=[country_col], value_vars=year_cols,
                                var_name='year', value_name='gini_score')

    # Приводимо до нашого єдиного стандарту назв
    df_gini_long = df_gini_long.rename(columns={country_col: 'country'})
    df_gini_long['country'] = 'Ukraine'
    df_gini_long = df_gini_long[['country', 'year', 'gini_score']]

    # Перетворюємо індекс на числа та відкидаємо порожні роки
    df_gini_long['gini_score'] = pd.to_numeric(df_gini_long['gini_score'], errors='coerce')
    df_gini_long = df_gini_long.dropna(subset=['gini_score'])

    print(df_gini_long.head())  # Виводимо перші рядки для перевірки
    dataframes_to_merge.append(clean_year_col(df_gini_long))

except Exception as e:
    print(f"Помилка Gini Index: {e}")
# =================================================================
# 11. Capital Investment regional distribution (from cap_investment_prepro_3_1
# =================================================================
try:
    print("Обробка: cap_investment...")
    file_path = os.path.join(folder_path, "Calculated_Capital_Investment_Metrics.csv")

    # Читаємо файл
    df_capinv = pd.read_csv(file_path)
    dataframes_to_merge.append(clean_year_col(df_capinv))

except Exception as e:
    print(f"Помилка cap_investment: {e}")

# =================================================================
# 12. Social Capital by Legatum Insitute indicators
# =================================================================
try:
    print("Обробка: social_capital...")
    file_path = os.path.join(folder_path, "Legatum_Social_Capital_Indicators_UA.csv")

    # Читаємо файл
    df_soc_cap = pd.read_csv(file_path)
    dataframes_to_merge.append(clean_year_col(df_soc_cap))

except Exception as e:
    print(f"Помилка cap_investment: {e}")

# =================================================================
# ФІНАЛЬНЕ МАСОВЕ ЗЛИТТЯ ВСІХ ДАТАФРЕЙМІВ
# =================================================================
print("\nЗлиття всіх показників у єдину матрицю...")

# Використовуємо reduce для послідовного outer join всіх зібраних таблиць
mega_master_df = reduce(lambda left, right: pd.merge(left, right, on=['country', 'year'], how='outer'),
                        dataframes_to_merge)

# Сортуємо за роками та видаляємо рядки, де рік порожній (наприклад, артефакти злиття)
mega_master_df = mega_master_df.dropna(subset=['year']).sort_values(by='year').reset_index(drop=True)

print("\n" + "=" * 80)
print("ГОТОВО! ФІНАЛЬНА ПАНЕЛЬНА МАТРИЦЯ ДЛЯ КОРЕЛЯЦІЇ:")
print("=" * 80)
# Виводимо транспоновано або перші рядки для перевірки
pd.set_option('display.max_columns', None)  # Щоб було видно всі колонки
print(mega_master_df.tail(20))  # Показуємо останні 15 років, вони найважливіші

# Збереження для подальшого аналізу
folder_path_2 = "data/analysis_ch_3"
mega_master_df.to_csv(os.path.join(folder_path_2, "CORRELATION_MASTER_PANEL_UKRAINE_3_1.csv"), index=False)