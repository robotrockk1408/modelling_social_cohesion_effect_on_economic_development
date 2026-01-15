import pandas as pd
import wbdata
import datetime

print("\n" + "=" * 60)
print("--- КРОК 6: ГІБРИДНИЙ ДАТАСЕТ (Long SC + Wide WB) ---")
print("=" * 60)

# 1. Завантажуємо ваш файл згуртованості (Long Format)
try:
    path_sc = r'D:\SC_GRP\git_clone\data\analysis\Social_Cohesion_Country_Level.csv'
    df_sc = pd.read_csv(path_sc)
    print(f"✅ Завантажено дані згуртованості: {len(df_sc)} записів")
    print(f"   (Формат залишається Long: один рядок = одна хвиля опитування)")
except FileNotFoundError:
    print(f"❌ Файл {path_sc} не знайдено!")
    exit()

# 2. Налаштування мапінгів
# Нам треба знати, як WB називає країни, щоб прив'язати їх до кодів "UA", "DE"...
iso2_to_wb_name = {
    'UA': 'Ukraine', 'DE': 'Germany', 'PL': 'Poland', 'CZ': 'Czechia',
    'SK': 'Slovak Republic', 'HU': 'Hungary', 'RO': 'Romania', 'SE': 'Sweden',
    'NL': 'Netherlands', 'DK': 'Denmark', 'FR': 'France', 'ES': 'Spain',
    'IT': 'Italy', 'PT': 'Portugal', 'BG': 'Bulgaria', 'HR': 'Croatia',
    'SI': 'Slovenia', 'AT': 'Austria', 'BE': 'Belgium', 'CY': 'Cyprus',
    'EE': 'Estonia', 'FI': 'Finland', 'IE': 'Ireland', 'LV': 'Latvia',
    'LT': 'Lithuania', 'LU': 'Luxembourg', 'MT': 'Malta', 'GB': 'United Kingdom'
}

# Додаємо колонку для злиття
df_sc['WB_Name'] = df_sc['Country'].map(iso2_to_wb_name)

# Для запиту до API нам потрібні ISO-3 коди (але wbdata їх сам знайде за назвами,
# проте надійніше мати список ISO-2 для конвертації, якщо треба).
# Тут ми використаємо назви країн з мапінгу для запиту (wbdata розуміє і коди, і назви).
# Але щоб отримати точний збіг, краще запитати по ISO кодах, а потім приєднати.

iso2_to_iso3 = {
    'AT': 'AUT', 'BE': 'BEL', 'BG': 'BGR', 'HR': 'HRV', 'CY': 'CYP',
    'CZ': 'CZE', 'DK': 'DNK', 'EE': 'EST', 'FI': 'FIN', 'FR': 'FRA',
    'DE': 'DEU', 'GR': 'GRC', 'HU': 'HUN', 'IE': 'IRL', 'IT': 'ITA',
    'LV': 'LVA', 'LT': 'LTU', 'LU': 'LUX', 'MT': 'MLT', 'NL': 'NLD',
    'PL': 'POL', 'PT': 'PRT', 'RO': 'ROU', 'SK': 'SVK', 'SI': 'SVN',
    'ES': 'ESP', 'SE': 'SWE', 'UA': 'UKR', 'GB': 'GBR'
}
target_iso3 = [iso2_to_iso3[c] for c in df_sc['Country'].unique() if c in iso2_to_iso3]

# 3. Часовий діапазон
# Беремо від найменшого року в опитуванні до найбільшого + 3 роки
min_year = int(df_sc['Year'].min())
max_year_orig = int(df_sc['Year'].max())
max_year_extended = max_year_orig + 3

print(f"Період макроекономічних даних: {min_year} - {max_year_extended}")
data_date = (datetime.datetime(min_year, 1, 1), datetime.datetime(max_year_extended, 1, 1))

# 4. Індикатори (Науковий набір)
indicators = {
    'NY.GDP.PCAP.PP.KD': 'GDP_PPP',  # ВВП на душу (ПКС, постійні ціни)
    'NE.GDI.FTOT.ZS': 'Capital_Form',  # Інвестиції (% ВВП)
    'SL.TLF.CACT.ZS': 'Labor_Part',  # Робоча сила (%)
    'SE.XPD.TOTL.GD.ZS': 'Edu_Exp'  # Витрати на освіту (% ВВП)
}

# 5. Завантаження даних (Long Format спочатку)
print(f"\nЗапит до World Bank API...")
try:
    # Завантажуємо дані по ISO-3 кодах
    df_wb_raw = wbdata.get_dataframe(indicators, country=target_iso3, date=data_date)

    # wbdata повертає індекс (country, date).
    # country тут буде Назвою ("Ukraine"), навіть якщо ми питали по ISO3.
    df_wb_raw.reset_index(inplace=True)

    # Перетворення дати
    df_wb_raw['date'] = df_wb_raw['date'].astype(int)
    df_wb_raw.rename(columns={'date': 'Year', 'country': 'WB_Name'}, inplace=True)

    print("✅ Дані World Bank завантажено.")

except Exception as e:
    print(f"❌ Помилка API: {e}")
    exit()

# 6. PIVOT: Перетворення WB у Широкий Формат
print("\nТрансформація WB у широкі часові ряди...")

# Pivot: Index=WB_Name, Columns=Year, Values=[Всі індикатори]
df_wb_wide = df_wb_raw.pivot(index='WB_Name', columns='Year', values=list(indicators.values()))

# Зараз колонки - це MultiIndex: ('GDP_PPP', 2017), ('GDP_PPP', 2018)...
# Треба їх "сплющити" в один рядок: GDP_PPP_2017
df_wb_wide.columns = [f"{ind}_{year}" for ind, year in df_wb_wide.columns]
df_wb_wide.reset_index(inplace=True)

print(f"Створено {len(df_wb_wide.columns)} макроекономічних змінних.")

# 7. ЗЛИТТЯ (HYBRID MERGE)
print("\nОб'єднання: Social Cohesion (Long) + Macroeconomy (Wide)...")

# Ми приєднуємо до кожного рядка згуртованості (наприклад, UA-2020)
# ВЕСЬ рядок економічної історії цієї країни (UA: GDP_2017...GDP_2025)
master_hybrid = pd.merge(df_sc, df_wb_wide, on='WB_Name', how='left')

# Чистка
master_hybrid.drop(columns=['WB_Name'], inplace=True)

# 8. Збереження
final_path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
master_hybrid.to_csv(final_path, index=False)

print(f"\n💾 ГІБРИДНИЙ ДАТАСЕТ ЗБЕРЕЖЕНО: {final_path}")
print(f"Кількість рядків: {len(master_hybrid)} (відповідає кількості хвиль опитування)")
print(f"Кількість колонок: {len(master_hybrid.columns)}")

# Приклад для перевірки
print("\nПриклад (перші 5 колонок):")
print(master_hybrid.iloc[:, :7].head().to_string())
print("\nПриклад економічних колонок (середина):")
# Показати пару колонок ВВП
gdp_cols = [c for c in master_hybrid.columns if 'GDP_PPP' in c][:4]
print(master_hybrid[['Country', 'Year'] + gdp_cols].head().to_string())