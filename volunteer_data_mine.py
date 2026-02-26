import pandas as pd
import os
import glob

# Налаштування шляхів
DATA_FOLDER = r"D:\SC_GRP\git_clone\data\volunteers"
OUTPUT_FILE = "data/analysis/unified_volunteer_hubs.csv"

# Єдиний стандарт колонок
UNIFIED_COLS = ['EDRPOU', 'Name', 'Address', 'Date']

# Розширений словник для мапінгу областей (додано всі обласні центри)
REGIONS_MAP = {
    'вінницька': 'Вінницька', 'вінниця': 'Вінницька',
    'волинська': 'Волинська', 'луцьк': 'Волинська',
    'дніпропетровська': 'Дніпропетровська', 'дніпро': 'Дніпропетровська', 'кривий ріг': 'Дніпропетровська',
    'донецька': 'Донецька', 'маріуполь': 'Донецька', 'краматорськ': 'Донецька',
    'житомирська': 'Житомирська', 'житомир': 'Житомирська',
    'закарпатська': 'Закарпатська', 'ужгород': 'Закарпатська', 'мукачево': 'Закарпатська',
    'запорізька': 'Запорізька', 'запоріжжя': 'Запорізька',
    'івано-франківська': 'Івано-Франківська', 'івано-франківськ': 'Івано-Франківська',
    'київська': 'Київська',  # Київ обробляється окремо
    'кіровоградська': 'Кіровоградська', 'кропивницький': 'Кіровоградська',
    'луганська': 'Луганська',
    'львівська': 'Львівська', 'львів': 'Львівська',
    'миколаївська': 'Миколаївська', 'миколаїв': 'Миколаївська',
    'одеська': 'Одеська', 'одеса': 'Одеська',
    'полтавська': 'Полтавська', 'полтава': 'Полтавська',
    'рівненська': 'Рівненська', 'рівне': 'Рівненська',
    'сумська': 'Сумська', 'суми': 'Сумська',
    'тернопільська': 'Тернопільська', 'тернопіль': 'Тернопільська',
    'харківська': 'Харківська', 'харків': 'Харківська',
    'херсонська': 'Херсонська', 'херсон': 'Херсонська',
    'хмельницька': 'Хмельницька', 'хмельницький': 'Хмельницька',
    'черкаська': 'Черкаська', 'черкаси': 'Черкаська',
    'чернівецька': 'Чернівецька', 'чернівці': 'Чернівецька',
    'чернігівська': 'Чернігівська', 'чернігів': 'Чернігівська'
}


def extract_region(address):
    """Витягує назву області з рядка адреси."""
    if pd.isna(address) or not isinstance(address, str):
        return 'Невизначено'

    addr_lower = address.lower()

    # Пріоритет для Києва (щоб не плутати з Київською областю)
    if 'м. київ' in addr_lower or 'місто київ' in addr_lower or 'м.київ' in addr_lower or 'м.киiв' in addr_lower:
        return 'м. Київ'

    for key, standard_name in REGIONS_MAP.items():
        if key in addr_lower:
            # Якщо знайдено 'київська', але в адресі є 'м. київ', це Київ, а не область
            if standard_name == 'Київська' and ('м. київ' in addr_lower or 'місто київ' in addr_lower):
                return 'м. Київ'
            return standard_name
    return 'Інше'


def read_and_unify_file(file_path):
    filename = os.path.basename(file_path)
    try:
        df_test = pd.read_excel(file_path, nrows=5)

        # 1. Формат Б (чистий експорт)
        if 'EDRPOUCode' in df_test.columns:
            df = pd.read_excel(file_path)
            df_unified = df[['EDRPOUCode', 'OrganizationName', 'OrgLocation', 'DateNotificationReceived']].copy()
            df_unified.columns = UNIFIED_COLS
            return df_unified

        # 2. Формат В (без заголовків)
        if str(df_test.columns[0]).strip() == '1' or df_test.iloc[0, 0] == 1:
            df = pd.read_excel(file_path, header=None)
            df_unified = df[[2, 1, 3, 9]].copy()
            df_unified.columns = UNIFIED_COLS
            return df_unified

        # 3. Формат А (бюрократичний)
        df = pd.read_excel(file_path, header=None)

        header_idx = -1
        for i in range(min(15, len(df))):
            row_str = ' '.join(df.iloc[i].astype(str).str.lower().values)
            # Шукаємо рядок, де є адреса та назва
            if 'адреса' in row_str and ('найменування' in row_str or 'організації' in row_str):
                header_idx = i
                break

        if header_idx != -1:
            df.columns = df.iloc[header_idx].astype(str).str.lower().str.replace('\n', ' ')
            df = df.iloc[header_idx + 1:].reset_index(drop=True)

            # Пошук колонок
            edrpou_col = next((c for c in df.columns if 'єдрпоу' in c or 'код' in c), None)
            name_col = next((c for c in df.columns if 'найменування' in c), None)
            addr_col = next((c for c in df.columns if 'місцезнаходження' in c or 'адреса' in c), None)
            date_col = next((c for c in df.columns if 'дата надходження' in c), None)

            # ВИПРАВЛЕННЯ: Якщо колонку ЄДРПОУ не знайдено (вона пуста), беремо ту, що ПЕРЕД адресою
            if not edrpou_col and addr_col:
                addr_idx = df.columns.get_loc(addr_col)
                edrpou_col = df.columns[addr_idx - 1]  # Колонка №4 в цих файлах

            if all([edrpou_col, name_col, addr_col, date_col]):
                df_unified = df[[edrpou_col, name_col, addr_col, date_col]].copy()
                df_unified.columns = UNIFIED_COLS
                return df_unified

        print(f"Попередження: Не вдалося автоматично розпізнати структуру у файлі {filename}")
        return pd.DataFrame(columns=UNIFIED_COLS)

    except Exception as e:
        print(f"Помилка читання файлу {filename}: {str(e)}")
        return pd.DataFrame(columns=UNIFIED_COLS)


def build_cohesion_dataset():
    all_files = glob.glob(os.path.join(DATA_FOLDER, "*.xlsx"))
    print(f"Знайдено файлів для обробки: {len(all_files)}\n")

    dataframes = []

    for file in all_files:
        print(f"Обробка {os.path.basename(file)}...")
        df_parsed = read_and_unify_file(file)
        if not df_parsed.empty:
            dataframes.append(df_parsed)

    if not dataframes:
        return

    master_df = pd.concat(dataframes, ignore_index=True)

    # Очищення ЄДРПОУ
    master_df['EDRPOU'] = master_df['EDRPOU'].astype(str).str.extract(r'(\d+)')
    master_df = master_df.dropna(subset=['EDRPOU'])
    master_df = master_df.drop_duplicates(subset=['EDRPOU'], keep='last')

    # Витягуємо область та рік
    master_df['Region'] = master_df['Address'].apply(extract_region)
    master_df['Year'] = master_df['Date'].astype(str).str.extract(r'(\d{4})')

    # Фільтрація років (2020-2026)
    master_df['Year'] = pd.to_numeric(master_df['Year'], errors='coerce')
    master_df = master_df[(master_df['Year'] >= 2015) & (master_df['Year'] <= 2026)]
    master_df['Year'] = master_df['Year'].astype(int)

    # Агрегація
    panel_data = master_df.groupby(['Region', 'Year']).size().reset_index(name='New_Volunteer_Hubs')

    # Збереження
    master_df.to_csv("volunteer_hubs_cleaned.csv", index=False, encoding='utf-8-sig')
    panel_data.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

    print(f"\nУспіх! Унікальних організацій знайдено: {len(master_df)}")
    print(f"Панельні дані збережено у: {OUTPUT_FILE}")

    print("\nСтатистика 'Інше' по роках (до і після нашого виправлення):")
    other_stats = panel_data[panel_data['Region'] == 'Інше']
    if not other_stats.empty:
        print(other_stats)
    else:
        print("Всі адреси успішно розпізнано! 'Інше' = 0")

    print("\nФрагмент панельних даних (Топ-10 результатів):")
    with pd.option_context('display.max_columns', None, 'display.width', 1000):
        print(panel_data.sort_values(by=['New_Volunteer_Hubs'], ascending=False).head(10))


if __name__ == "__main__":
    build_cohesion_dataset()