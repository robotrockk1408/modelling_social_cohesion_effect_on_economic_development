import pandas as pd
import wbdata
import datetime

print("\n" + "=" * 60)
print("--- ОНОВЛЕННЯ ДАТАСЕТУ: ДОДАВАННЯ GINI ТА UNEMPLOYMENT ---")
print("=" * 60)

# 1. Завантаження поточного Hybrid датасету
file_path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'

try:
    df = pd.read_csv(file_path)
    print(f"✅ Датасет завантажено. Розмір: {df.shape}")
except FileNotFoundError:
    print(f"❌ Файл {file_path} не знайдено!")
    exit()

# 2. Відновлення ключа для злиття (WB_Name)
# Оскільки ми могли видалити його раніше, відновимо його з коду країни
iso2_to_wb_name = {
    'UA': 'Ukraine', 'DE': 'Germany', 'PL': 'Poland', 'CZ': 'Czechia',
    'SK': 'Slovak Republic', 'HU': 'Hungary', 'RO': 'Romania', 'SE': 'Sweden',
    'NL': 'Netherlands', 'DK': 'Denmark', 'FR': 'France', 'ES': 'Spain',
    'IT': 'Italy', 'PT': 'Portugal', 'BG': 'Bulgaria', 'HR': 'Croatia',
    'SI': 'Slovenia', 'AT': 'Austria', 'BE': 'Belgium', 'CY': 'Cyprus',
    'EE': 'Estonia', 'FI': 'Finland', 'IE': 'Ireland', 'LV': 'Latvia',
    'LT': 'Lithuania', 'LU': 'Luxembourg', 'MT': 'Malta', 'GB': 'United Kingdom'
}

# Створюємо колонку, якщо її немає
if 'WB_Name' not in df.columns:
    df['WB_Name'] = df['Country'].map(iso2_to_wb_name)
    print("🔄 Колонка WB_Name відновлена для злиття.")

# 3. Налаштування запиту до World Bank
# ISO3 коди для запиту
iso2_to_iso3 = {
    'AT': 'AUT', 'BE': 'BEL', 'BG': 'BGR', 'HR': 'HRV', 'CY': 'CYP',
    'CZ': 'CZE', 'DK': 'DNK', 'EE': 'EST', 'FI': 'FIN', 'FR': 'FRA',
    'DE': 'DEU', 'GR': 'GRC', 'HU': 'HUN', 'IE': 'IRL', 'IT': 'ITA',
    'LV': 'LVA', 'LT': 'LTU', 'LU': 'LUX', 'MT': 'MLT', 'NL': 'NLD',
    'PL': 'POL', 'PT': 'PRT', 'RO': 'ROU', 'SK': 'SVK', 'SI': 'SVN',
    'ES': 'ESP', 'SE': 'SWE', 'UA': 'UKR', 'GB': 'GBR'
}
target_iso3 = [iso2_to_iso3[c] for c in df['Country'].unique() if c in iso2_to_iso3]

# Індикатори
indicators = {
    'SI.POV.GINI': 'Gini_Index',  # Gini Index (0-100)
    'SL.UEM.TOTL.ZS': 'Unemployment'  # Unemployment, total (% of total labor force)
}

# Період: 2017 - 2022
data_date = (datetime.datetime(2017, 1, 1), datetime.datetime(2022, 1, 1))

print(f"\nЗапит даних Gini та Unemployment для {len(target_iso3)} країн за 2017-2022...")

try:
    # Завантаження
    df_wb = wbdata.get_dataframe(indicators, country=target_iso3, date=data_date)

    # Обробка
    df_wb.reset_index(inplace=True)
    df_wb['date'] = df_wb['date'].astype(int)
    df_wb.rename(columns={'date': 'Year', 'country': 'WB_Name'}, inplace=True)

    print("✅ Дані завантажено успішно.")

except Exception as e:
    print(f"❌ Помилка API World Bank: {e}")
    exit()

# 4. Трансформація в широкий формат (Pivoting)
print("Трансформація в широкий формат...")

# Pivot: Index=WB_Name, Columns=Year, Values=[Gini, Unemployment]
df_wide = df_wb.pivot(index='WB_Name', columns='Year', values=['Gini_Index', 'Unemployment'])

# "Сплющення" назв колонок: Gini_Index_2017, Unemployment_2022
df_wide.columns = [f"{col}_{year}" for col, year in df_wide.columns]
df_wide.reset_index(inplace=True)

print(f"Створено нові колонки: {list(df_wide.columns)[1:5]} ...")

# 5. Об'єднання з основним датасетом
print("Об'єднання даних...")

# Видаляємо старі колонки Gini/Unemployment, якщо вони вже там були, щоб не було дублів (_x, _y)
cols_to_remove = [c for c in df_wide.columns if c in df.columns and c != 'WB_Name']
if cols_to_remove:
    df.drop(columns=cols_to_remove, inplace=True)

# Merge
df_updated = pd.merge(df, df_wide, on='WB_Name', how='left')

# 6. Збереження
# Можна перезаписати той самий файл або створити новий
output_path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
df_updated.to_csv(output_path, index=False)

print(f"\n💾 ДАТАСЕТ ОНОВЛЕНО: {output_path}")
print(f"Нова розмірність: {df_updated.shape}")

# Перевірка для України
print("\nПриклад даних для України (2020):")
cols_check = ['Country'] + [c for c in df_updated.columns if '2020' in c and ('Gini' in c or 'Unemployment' in c)]
print(df_updated[df_updated['Country'] == 'UA'][cols_check].to_string(index=False))