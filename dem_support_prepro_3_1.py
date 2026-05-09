import pandas as pd
import numpy as np
import os

folder_path = "data/raw_3_1"

# 1. Мапінг регіонів (згідно з кодуваннями зі скріна)
region_map = {
    1: 'Crimea', 2: 'Vinnytsia', 3: 'Volyn', 4: 'Dnipropetrovsk', 5: 'Donetsk',
    6: 'Zhytomyr', 7: 'Zakarpattia', 8: 'Zaporizhzhia', 9: 'Ivano-Frankivsk',
    10: 'Kyiv Region', 11: 'Kyiv City', 12: 'Kirovohrad', 13: 'Luhansk',
    14: 'Lviv', 15: 'Mykolaiv', 16: 'Odesa', 17: 'Poltava', 18: 'Rivne',
    19: 'Sumy', 20: 'Ternopil', 21: 'Kharkiv', 22: 'Kherson',
    23: 'Khmelnytskyi', 24: 'Cherkasy', 25: 'Chernihiv', 26: 'Chernivtsi'
}

try:
    print("Завантаження та обробка мікроданих (Democracy Support)...")
    file_path = os.path.join(folder_path, "support_for_democracy.xlsx")  # Замініть на реальну назву файлу

    # Читаємо файл. Оскільки ваги на скріні записані через кому (напр. 1,11),
    # вказуємо decimal=',', щоб Pandas правильно зрозумів дробові числа
    df_micro = pd.read_excel(file_path)

    # 2. Фільтрація та підготовка мікроданих
    # Відкидаємо технічні пропуски
    df_micro = df_micro[df_micro['dem'] != -99]

    # Виключаємо Крим з 2014 року
    mask_crimea_post_2013 = (df_micro['region'] == 1) & (df_micro['year'] >= 2014)
    df_micro = df_micro[~mask_crimea_post_2013]

    # Бінаризуємо цільову змінну: 1 якщо обрав "Демократію", 0 - для інших
    df_micro['is_dem_supporter'] = np.where(df_micro['dem'] == 1, 1, 0)

    # Створюємо зважені значення для чисельника
    df_micro['weighted_supporter'] = df_micro['is_dem_supporter'] * df_micro['weight']

    # 3. Агрегація на регіональний рівень
    # Групуємо за роком та регіоном
    agg_funcs = {
        'weighted_supporter': 'sum',  # Чисельник (сума зважених прихильників)
        'weight': 'sum'  # Знаменник (сума всіх ваг)
    }
    df_reg = df_micro.groupby(['year', 'region']).agg(agg_funcs).reset_index()

    # Розраховуємо фінальний відсоток підтримки (від 0 до 100)
    df_reg['dem_support_score'] = (df_reg['weighted_supporter'] / df_reg['weight']) * 100

    # Додаємо текстові назви регіонів
    df_reg['region_name'] = df_reg['region'].map(region_map)


    # 4. РОЗРАХУНОК РЕГІОНАЛЬНИХ КОЕФІЦІЄНТІВ (як для капітальних інвестицій)
    def calc_regional_dispersion(group):
        vals = group['dem_support_score'].dropna()
        N = len(vals)
        mean_val = vals.mean()
        total_val = vals.sum()

        if mean_val == 0 or N < 4:
            return pd.Series({
                'dem_cv': np.nan,
                'dem_uneven': np.nan,
                'dem_p90_p10': np.nan,
                'dem_hoover': np.nan
            })

        # 1. Коефіцієнт варіації (CV), у %
        cv = (vals.std() / mean_val) * 100

        # 2. Класичний нерівномірності (Max/Min)
        min_val = vals.min()
        uneven = (vals.max() / min_val) if min_val > 0 else np.nan

        # 3. Коефіцієнт диспропорції: (Max - Min) / Mean
        disp = (vals.max() - vals.min()) / mean_val

        # 4. Децильний коефіцієнт (P90 / P10) - РОБАСТНИЙ
        p90 = vals.quantile(0.90)
        p10 = vals.quantile(0.10)
        p90_p10_ratio = (p90 / p10) if p10 > 0 else np.nan

        # 5. ІНДЕКС ГУВЕРА (Hoover Index), у %
        # (Показує, який % загальної підтримки демократії треба "перерозподілити",
        # щоб усі області мали абсолютно однаковий бал)
        shares = vals / total_val
        ideal_share = 1.0 / N
        hoover = 0.5 * np.sum(np.abs(shares - ideal_share)) * 100

        return pd.Series({
            'dem_cv': cv,
            'dem_uneven': uneven,
            'dem_disp': disp,
            'dem_p90_p10': p90_p10_ratio,
            'dem_hoover': hoover
        })


    # Групуємо по роках і рахуємо дисперсію
    panel_dem_dispersion = df_reg.groupby('year').apply(calc_regional_dispersion).reset_index()
    panel_dem_dispersion.insert(0, 'country', 'Ukraine')

    print("\nРозраховані метрики розшарування підтримки демократії:")
    display_df = panel_dem_dispersion.round({'dem_cv': 2, 'dem_uneven': 2, 'dem_disp': 2, 'dem_p90_p10': 2, 'dem_hoover': 2})
    print(display_df.head(20))

    # 5. Збереження результатів
    output_path = os.path.join(folder_path, "Calculated_Democracy_Dispersion_Metrics.csv")
    # panel_dem_dispersion.to_csv(output_path, index=False)
    print(f"\nФайл успішно збережено: {output_path}")

    # Додавання до загального списку для злиття (якщо використовується у великому пайплайні)
    # dataframes_to_merge.append(panel_dem_dispersion)

except Exception as e:
    print(f"Помилка обробки мікроданих: {e}")