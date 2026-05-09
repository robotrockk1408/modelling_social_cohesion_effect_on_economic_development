import pandas as pd
import numpy as np
import os

folder_path = "data/raw_3_1"

# =================================================================
# АВТОРСЬКІ МЕТРИКИ: Регіональна рівномірність капітальних інвестицій
# =================================================================
try:
    print("Обробка: capital_investment (Регіональні розрахунки)...")
    file_path_cap = os.path.join(folder_path, "capital_investment.xlsx")
    df_cap = pd.read_excel(file_path_cap)

    # 1. Універсальний пошук колонок (захист від дублікатів та зсувів у Держстаті)
    # Шукаємо колонку, де є назви областей (наприклад, 'Вінницька')
    region_col = [col for col in df_cap.columns if df_cap[col].astype(str).str.contains('Вінницька', na=False).any()][0]

    # Шукаємо колонку з роками (де є 2010 або інший рік)
    year_col = [col for col in df_cap.columns if
                df_cap[col].astype(str).str.contains('2010', na=False).any() and df_cap[col].nunique() < 50][0]

    # Шукаємо колонку зі значеннями
    val_col = [col for col in df_cap.columns if 'значення' in str(col).lower() or 'value' in str(col).lower()][0]

    # Витягуємо лише потрібне та стандартизуємо назви
    df_clean = df_cap[[region_col, year_col, val_col]].copy()
    df_clean.columns = ['region', 'year', 'value']

    # 2. Фільтруємо дані
    # Очищуємо назви від зайвих символів та пробілів
    df_clean['region'] = df_clean['region'].astype(str).str.strip().str.replace('"', '')

    # Розширений список виключень (додаємо технічні категорії)
    exclude_list = ['Україна', 'Крим', 'Севастополь', 'нерозподілені', 'поза межами']
    pattern = '|'.join(exclude_list)

    df_regions = df_clean[~df_clean['region'].str.contains(pattern, case=False, na=False)].copy()

    # Перетворюємо на числа
    df_regions['value'] = pd.to_numeric(df_regions['value'], errors='coerce')

    # КРИТИЧНИЙ МОМЕНТ: Порогова фільтрація
    # Виключаємо записи менше 100 000 тис. грн (100 млн грн)
    # Це прибере "фантомні" записи, які ламають нерівномірність (Max/Min)
    df_regions = df_regions[df_regions['value'] > 100000]

    # Діагностика для вас: перевіримо, хто став мінімумом у "проблемних" роках
    for y in [2018, 2019, 2020]:
        year_data = df_regions[df_regions['year'] == y]
        if not year_data.empty:
            min_row = year_data.loc[year_data['value'].idxmin()]
            print(f"Рік {y}: Мінімум - {min_row['region']} ({min_row['value']:.0f} тис. грн)")


    # 3. ФУНКЦІЯ РОЗРАХУНКУ КОЕФІЦІЄНТІВ (застосовується до кожного року)
    def calc_regional_metrics(group):
        vals = group['value']
        N = len(vals)
        mean_val = vals.mean()
        total_val = vals.sum()

        if mean_val == 0 or len(vals) == 0:
            return pd.Series({'cap_inv_cv': np.nan, 'cap_inv_uneven': np.nan, 'cap_inv_disp': np.nan})

        # 1. Коефіцієнт варіації (CV): (Стандартне відхилення / Середнє) * 100
        cv = (vals.std() / mean_val) * 100

        # 2. Коефіцієнт нерівномірності: Max / Min (У скільки разів лідер випереджає аутсайдера)
        min_val = vals.min()
        uneven = (vals.max() / min_val) if min_val > 0 else np.nan

        # 3. Коефіцієнт диспропорції: (Max - Min) / Mean
        disp = (vals.max() - vals.min()) / mean_val

        # 4. Децильний коефіцієнт (P90 / P10) - РОБАСТНИЙ
        p90 = vals.quantile(0.90)
        p10 = vals.quantile(0.10)
        p90_p10_ratio = (p90 / p10) if p10 > 0 else np.nan

        # 5. ІНДЕКС ГУВЕРА (Hoover Index), у %
        # Рахуємо частку кожного регіону (share) та ідеальну частку (1/N)
        shares = vals / total_val
        ideal_share = 1.0 / N
        # Сума модулів різниць, поділена на 2
        hoover = 0.5 * np.sum(np.abs(shares - ideal_share)) * 100

        return pd.Series({
            'cap_inv_cv': cv,
            'cap_inv_uneven': uneven,
            'cap_inv_disp': disp,
            'cap_inv_p90_p10': p90_p10_ratio,
            'cap_inv_hoover': hoover
        })


    # 4. Групуємо по роках і рахуємо метрики
    panel_cap_inv = df_regions.groupby('year').apply(calc_regional_metrics).reset_index()

    # 5. Підготовка до злиття у загальну панель
    panel_cap_inv.insert(0, 'country', 'Ukraine')

    print("\nРозраховані регіональні метрики інвестицій:")
    print(panel_cap_inv.head(15))

    # Зберігаємо як окремий CSV файл (за вашим запитом)
    output_cap_path = os.path.join(folder_path, "Calculated_Capital_Investment_Metrics.csv")
    panel_cap_inv.to_csv(output_cap_path, index=False)
    print(f"\nФайл успішно збережено: {output_cap_path}")

    # Додаємо до нашого списку датафреймів для фінального мега-злиття
    # dataframes_to_merge.append(clean_year_col(panel_cap_inv))

except Exception as e:
    print(f"Помилка розрахунку регіональних інвестицій: {e}")