import pandas as pd
import os
import glob

# --- НАЛАШТУВАННЯ ШЛЯХІВ ---
RAW_DIR = r"D:\SC_GRP\git_clone\data\raw"
OUT_DIR = r"D:\SC_GRP\git_clone\data\analysis"
OUTPUT_FILE = os.path.join(OUT_DIR, "accidents_panel_2017_2025.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# =====================================================================
# --- НАЛАШТУВАННЯ ІНДЕКСІВ КОЛОНОК (ДЛЯ ЗЕЛЕНОЇ СЕКЦІЇ) ---
# Увага: в pandas колонки рахуються з нуля! (A=0, B=1, C=2, D=3, E=4, F=5)

# Для 2017-2019 років:
TARGET_COL_2017_2020 = 5

# Для 2020-2025 років:
TARGET_COL_2021_2025 = 2


# =====================================================================

def clean_region_name(name):
    """Очищає назву регіону від маркерів окупації та уніфікує Київ."""
    if pd.isna(name):
        return str(name)
    name = str(name).strip().replace('*', '')
    if name.lower() in ['київ', 'м.київ', 'місто київ', 'м. київ']:
        return 'м. Київ'
    return name


def process_dtp_files():
    print("Починаю збірку панельного датасету ДТП...\n")
    all_files = glob.glob(os.path.join(RAW_DIR, "DTP-*.xlsx"))

    if not all_files:
        print(f"Файли не знайдені у папці {RAW_DIR}.")
        return

    panel_data = []

    for file_path in all_files:
        filename = os.path.basename(file_path)

        try:
            year = int(filename.split('-')[1].split('.')[0])
        except (IndexError, ValueError):
            print(f"Пропускаю файл {filename}: не вдалося визначити рік.")
            continue

        print(f"Обробка {filename} (Рік: {year})...")

        if year <= 2019:
            sheet_name = '1.'
            fallback_sheet = 0
            target_col_idx = TARGET_COL_2017_2020
        elif year == 2020:
            sheet_name = '2'
            fallback_sheet = 1
            target_col_idx = TARGET_COL_2017_2020
        else:
            sheet_name = '2'
            fallback_sheet = 1
            target_col_idx = TARGET_COL_2021_2025

        try:
            try:
                df_raw = pd.read_excel(file_path, sheet_name=sheet_name, header=None)
            except ValueError:
                df_raw = pd.read_excel(file_path, sheet_name=fallback_sheet, header=None)

            # --- РОЗУМНИЙ ПОШУК КОЛОНКИ З РЕГІОНАМИ ---
            region_col_idx = None
            start_idx = None

            # Перевіряємо перші 5 колонок, щоб знайти, де саме написані області
            for col in df_raw.columns[:5]:
                start_mask = df_raw[col].astype(str).str.contains('Вінницька', case=False, na=False)
                if start_mask.any():
                    region_col_idx = col
                    start_idx = df_raw[start_mask].index[0]
                    break

            if region_col_idx is None:
                print(f"  [Помилка] Не знайдено 'Вінницька' у {filename} (перевірено перші 5 колонок).")
                continue

            # Шукаємо кінець таблиці в тій самій колонці
            end_mask = df_raw[region_col_idx].astype(str).str.contains('УСЬОГО|ВСЬОГО', case=False, na=False)
            end_idx = df_raw[end_mask].index[0] if end_mask.any() else len(df_raw)

            # Вирізання даних
            df_data = df_raw.iloc[start_idx:end_idx].copy()

            # ЧИТАННЯ ЗЕЛЕНОЇ СЕКЦІЇ (тепер відносно знайденої колонки регіону)
            df_data = df_data[[region_col_idx, target_col_idx]].copy()
            df_data.columns = ['Region', 'Accidents_Count']

            # Очищення та типізація
            df_data['Region'] = df_data['Region'].apply(clean_region_name)
            df_data['Year'] = year

            df_data = df_data.dropna(subset=['Accidents_Count'])
            df_data['Accidents_Count'] = pd.to_numeric(df_data['Accidents_Count'], errors='coerce')
            df_data = df_data.dropna(subset=['Accidents_Count'])
            df_data['Accidents_Count'] = df_data['Accidents_Count'].astype(int)

            panel_data.append(df_data)

        except Exception as e:
            print(f"  [Помилка] Збій при обробці файлу {filename}: {str(e)}")

    if panel_data:
        master_panel = pd.concat(panel_data, ignore_index=True)
        master_panel = master_panel.sort_values(by=['Region', 'Year']).reset_index(drop=True)

        master_panel.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

        print(f"\nГотово! Зібрано записів: {len(master_panel)}")
        print(f"Файл збережено: {OUTPUT_FILE}")
        print("\nФрагмент датасету (перші 5 та останні 5 рядків):")
        with pd.option_context('display.max_rows', 10):
            print(master_panel)
    else:
        print("\nНе вдалося сформувати датасет.")


if __name__ == "__main__":
    process_dtp_files()