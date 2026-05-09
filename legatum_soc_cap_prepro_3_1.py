import pandas as pd
import os
import re

folder_path = "data/raw_3_1"

try:
    print("Обробка: Legatum Prosperity Index (Social Capital)...")
    file_path_legatum = os.path.join(folder_path, "legatum_social_capital_ua.xlsx")  # Змініть на вашу назву файлу

    # Читаємо файл
    df_leg = pd.read_excel(file_path_legatum)

    # 1. Фільтруємо: Тільки Україна і тільки домен Social Capital
    df_leg = df_leg[
        (df_leg['area_name'] == 'Ukraine') &
        (df_leg['pillar_name'] == 'Social Capital')
        ].copy()

    # 2. Відбираємо колонки: Назва елементу та всі колонки з роками (score_2007, score_2008...)
    score_cols = [col for col in df_leg.columns if str(col).startswith('score_')]
    keep_cols = ['element_name'] + score_cols
    df_leg_filtered = df_leg[keep_cols]

    # 3. Розгортаємо широку таблицю у довгу (Melt)
    df_long = df_leg_filtered.melt(
        id_vars=['element_name'],
        value_vars=score_cols,
        var_name='year_raw',
        value_name='score'
    )

    # 4. Очищаємо роки (витягуємо цифри з "score_2007" -> 2007)
    df_long['year'] = df_long['year_raw'].astype(str).str.extract(r'(\d{4})').astype(int)

    # Відкидаємо порожні значення (на випадок, якщо якихось років немає)
    df_long['score'] = pd.to_numeric(df_long['score'], errors='coerce')
    df_long = df_long.dropna(subset=['score'])

    # 5. Перетворюємо елементи на окремі колонки (Pivot)
    panel_legatum = df_long.pivot_table(
        index='year',
        columns='element_name',
        values='score'
    ).reset_index()

    # 6. Перейменовуємо колонки на зручні для моделі (змієподібний регістр)
    rename_map = {
        'Personal and Family Relationships': 'legatum_family',
        'Social Networks': 'legatum_networks',
        'Interpersonal Trust': 'legatum_trust',
        'Civic and Social Participation': 'legatum_civic_part',
        'Social Tolerance': 'legatum_tolerance'
    }
    panel_legatum = panel_legatum.rename(columns=rename_map)

    # Додаємо країну для панельного формату
    panel_legatum.insert(0, 'country', 'Ukraine')

    print("\nПідготовлені дані Legatum (Social Capital):")
    print(panel_legatum.head(15))

    # 7. Збереження результатів
    output_path = os.path.join(folder_path, "Legatum_Social_Capital_Indicators_UA.csv")
    panel_legatum.to_csv(output_path, index=False)
    print(f"\nФайл успішно збережено: {output_path}")

except Exception as e:
    print(f"Помилка обробки Legatum: {e}")