import pandas as pd
import glob
import os
import re
from functools import reduce # Потрібно для масового злиття таблиць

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

### FSI #######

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
# ЗБІРКА ТА ЗЛИТТЯ ДАТАФРЕЙМІВ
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
    df_hdr = df_hdr[(df_hdr['country'] == 'Ukraine') & (df_hdr['indicator'] == 'hdi')].copy()
    df_hdr = df_hdr[['country', 'year', 'value']]
    df_hdr.columns = ['country', 'year', 'hdi_score']
    df_hdr['hdi_score'] = pd.to_numeric(df_hdr['hdi_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_hdr))
except Exception as e:
    print(f"Помилка HDR (HDI): {e}")

# =================================================================
# 3. EGDI (E-Government Development Index) - ШИРОКИЙ ФОРМАТ
# =================================================================
try:
    print("Обробка: EGDI...")
    df_egdi = pd.read_csv(os.path.join(folder_path, "EGDI.csv"))
    # Шукаємо рядок України
    df_egdi = df_egdi[df_egdi['REF_AREA_LABEL'].str.contains('Ukraine', case=False, na=False)]
    # Залишаємо лише сам індекс (відкидаємо субіндекси, якщо вони є)
    df_egdi = df_egdi[df_egdi['INDICATOR_LABEL'].str.contains('E-Government Development Index', case=False, na=False)]

    # Знаходимо всі колонки, які є роками (складаються лише з цифр)
    year_cols = [col for col in df_egdi.columns if str(col).isdigit()]

    # MELT: перетворюємо широку таблицю на довгу
    df_egdi_long = df_egdi.melt(id_vars=['REF_AREA_LABEL'], value_vars=year_cols,
                                var_name='year', value_name='egdi_score')
    df_egdi_long = df_egdi_long.rename(columns={'REF_AREA_LABEL': 'country'})
    df_egdi_long['egdi_score'] = pd.to_numeric(df_egdi_long['egdi_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_egdi_long))
except Exception as e:
    print(f"Помилка EGDI: {e}")

# =================================================================
# 4. E-Participation Index (EGOV DATA history)
# =================================================================
try:
    print("Обробка: EGOV_DATA_history...")
    df_egov = pd.read_csv(os.path.join(folder_path, "EGOV_DATA_history.csv"))
    df_egov = df_egov[df_egov['Country Name'] == 'Ukraine'].copy()
    # Беремо лише E-Participation, оскільки E-Government вже є вище
    df_egov = df_egov[['Country Name', 'Survey Year', 'E-Participation Index']]
    df_egov.columns = ['country', 'year', 'epart_score']
    df_egov['epart_score'] = pd.to_numeric(df_egov['epart_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_egov))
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
    df_db = pd.read_excel(os.path.join(folder_path, "P_Data_Extract_From_Doing_Business.xlsx"))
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
def process_gci(filepath):
    df_gci = pd.read_csv(filepath)
    df_gci = df_gci[df_gci['REF_AREA_LABEL'].str.contains('Ukraine', case=False, na=False)]
    df_gci = df_gci[df_gci['INDICATOR_LABEL'].str.contains('Global Competitiveness Index', case=False, na=False)]

    # Фільтруємо лише рядки з підсумковим Score/Value (відкидаємо Rank та інше)
    if 'UNIT_MEASURE_LABEL' in df_gci.columns:
        df_gci = df_gci[df_gci['UNIT_MEASURE_LABEL'].str.contains('Score|Value', case=False, na=False)]

    year_cols = [col for col in df_gci.columns if str(col).isdigit()]
    df_gci_long = df_gci.melt(id_vars=['REF_AREA_LABEL'], value_vars=year_cols,
                              var_name='year', value_name='gci_score')
    df_gci_long = df_gci_long.rename(columns={'REF_AREA_LABEL': 'country'})
    df_gci_long['gci_score'] = pd.to_numeric(df_gci_long['gci_score'], errors='coerce')
    return df_gci_long[['country', 'year', 'gci_score']]


try:
    print("Обробка: GCI 2007 та 2017...")
    df_gci_07 = process_gci(os.path.join(folder_path, "GCI_2007.csv"))
    df_gci_17 = process_gci(os.path.join(folder_path, "GCI_2017.csv"))

    # Зшиваємо обидва GCI докупи по вертикалі, видаляємо дублікати років
    df_gci_combined = pd.concat([df_gci_07, df_gci_17]).dropna(subset=['gci_score'])
    df_gci_combined = df_gci_combined.drop_duplicates(subset=['year'])
    dataframes_to_merge.append(clean_year_col(df_gci_combined))
except Exception as e:
    print(f"Помилка GCI: {e}")

# =================================================================
# 10. Gini Index - ШИРОКИЙ ФОРМАТ
# =================================================================
try:
    print("Обробка: gini_index...")
    df_gini = pd.read_excel(os.path.join(folder_path, "gini_index.xlsx"))
    df_gini = df_gini[df_gini['Country Name'] == 'Ukraine']

    year_cols = [col for col in df_gini.columns if str(col).isdigit()]
    df_gini_long = df_gini.melt(id_vars=['Country Name'], value_vars=year_cols,
                                var_name='year', value_name='gini_score')
    df_gini_long = df_gini_long.rename(columns={'Country Name': 'country'})
    df_gini_long = df_gini_long[['country', 'year', 'gini_score']]
    df_gini_long['gini_score'] = pd.to_numeric(df_gini_long['gini_score'], errors='coerce')
    dataframes_to_merge.append(clean_year_col(df_gini_long))
except Exception as e:
    print(f"Помилка Gini Index: {e}")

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
print(mega_master_df.tail(15))  # Показуємо останні 15 років, вони найважливіші

# Збереження для подальшого аналізу
# mega_master_df.to_csv(os.path.join(folder_path, "MEGA_MASTER_PANEL_UKRAINE.csv"), index=False)