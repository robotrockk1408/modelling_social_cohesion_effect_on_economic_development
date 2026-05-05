import xml.etree.ElementTree as ET
import pandas as pd
from collections import defaultdict
import datetime

# --- КОНФІГУРАЦІЯ ---
FILE_PATH = r"D:\SC_GRP\git_clone\data\raw\UO.xml"  # Перевір шлях
OUTPUT_FILE = 'ngo_stats_2020_2025.csv'

# Цільові ОПФ (шукаємо входження цих слів у тег <OPF>)
TARGET_OPF_KEYWORDS = [
    'ГРОМАДСЬКА ОРГАНІЗАЦІЯ',
    'БЛАГОДІЙНА ОРГАНІЗАЦІЯ',
    'БЛАГОДІЙНИЙ ФОНД',
    'ОБ`ЄДНАННЯ СПІВВЛАСНИКІВ БАГАТОКВАРТИРНОГО БУДИНКУ'  # Опціонально, якщо це цікавить
]

# Словник областей
REGIONS_MAP = {
    'Вінницька': 'Вінницька', 'Волинська': 'Волинська', 'Дніпропетровська': 'Дніпропетровська',
    'Донецька': 'Донецька', 'Житомирська': 'Житомирська', 'Закарпатська': 'Закарпатська',
    'Запорізька': 'Запорізька', 'Івано-Франківська': 'Івано-Франківська', 'Київська': 'Київська',
    'м. Київ': 'м. Київ', 'місто Київ': 'м. Київ', 'Кіровоградська': 'Кіровоградська',
    'Луганська': 'Луганська', 'Львівська': 'Львівська', 'Миколаївська': 'Миколаївська',
    'Одеська': 'Одеська', 'Полтавська': 'Полтавська', 'Рівненська': 'Рівненська',
    'Сумська': 'Сумська', 'Тернопільська': 'Тернопільська', 'Харківська': 'Харківська',
    'Херсонська': 'Херсонська', 'Хмельницька': 'Хмельницька', 'Черкаська': 'Черкаська',
    'Чернівецька': 'Чернівецька', 'Чернігівська': 'Чернігівська'
}


def extract_region(address_str):
    if not address_str: return None
    for key, value in REGIONS_MAP.items():
        if key in address_str: return value
    if 'Київ' in address_str and 'Київська' not in address_str: return 'м. Київ'
    return 'Інше'


def parse_edr_real():
    print(f"Починаю аналіз файлу: {FILE_PATH} ...")

    stats = defaultdict(lambda: defaultdict(int))
    count_total = 0
    count_found = 0

    # Прапорець, щоб вивести структуру першої знайденої ГО (для перевірки адреси)
    debug_printed = False

    context = ET.iterparse(FILE_PATH, events=("end",))
    context = iter(context)

    for event, elem in context:
        if elem.tag == 'SUBJECT':
            count_total += 1
            if count_total % 50000 == 0:
                print(f"Оброблено {count_total} записів... Знайдено ГО: {count_found}")

            # 1. Перевірка ОПФ (Організаційно-правова форма)
            opf_node = elem.find('OPF')
            opf_text = opf_node.text.upper() if (opf_node is not None and opf_node.text) else ""

            # Якщо це ГО або Благодійний фонд
            if any(k in opf_text for k in TARGET_OPF_KEYWORDS):

                # --- ДІАГНОСТИКА (виведемо всі поля першої знайденої ГО) ---
                if not debug_printed:
                    print("\n--- [DEBUG] Знайдено першу цільову організацію! ---")
                    print(f"OPF: {opf_text}")
                    # Виведемо всі доступні теги, щоб знайти Адресу
                    print("Доступні теги всередині SUBJECT:")
                    for child in elem:
                        print(f" - <{child.tag}>: {str(child.text)[:50]}...")
                    debug_printed = True
                    print("-" * 50 + "\n")

                # 2. Дата реєстрації
                # Формат у тезі: "13.09.2024; 13.09.2024; ..."
                reg_node = elem.find('REGISTRATION')
                reg_text = reg_node.text if (reg_node is not None and reg_node.text) else ""

                if reg_text:
                    try:
                        # Беремо першу дату до крапки з комою
                        date_part = reg_text.split(';')[0].strip()
                        # Парсимо DD.MM.YYYY
                        dt = datetime.datetime.strptime(date_part, '%d.%m.%Y')
                        year = dt.year

                        if 2020 <= year <= 2025:
                            # 3. Адреса
                            # УВАГА: Тут ми шукаємо ADDRESS. Якщо в DEBUG вище ти побачиш інший тег (напр. LOCATION),
                            # зміни цей рядок.
                            addr_node = elem.find('ADDRESS')
                            if addr_node is None: addr_node = elem.find('LOCATION')  # Спробуємо варіанти

                            addr_text = addr_node.text if (addr_node is not None) else ""

                            region = extract_region(addr_text)
                            if region:
                                stats[region][year] += 1
                                count_found += 1

                    except (ValueError, IndexError):
                        pass  # Помилка дати

            elem.clear()  # Очищення пам'яті

    print(f"\nЗавершено! Всього записів: {count_total}. Знайдено ГО/БФ: {count_found}")
    return stats


def save_csv(stats):
    rows = []
    for reg, years in stats.items():
        for y, c in years.items():
            rows.append({'Region': reg, 'Year': y, 'Count': c})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(['Region', 'Year'])
        df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
        print(f"Дані збережено: {OUTPUT_FILE}")
        print(df.head())
    else:
        print("Датафрейм порожній.")


if __name__ == "__main__":
    data = parse_edr_real()
    if data:
        save_csv(data)