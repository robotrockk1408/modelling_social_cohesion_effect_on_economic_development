import pandas as pd
import numpy as np
import os

# Задаємо шлях до папки з файлами
folder_path = "data/raw_3_1"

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

# Увага: Показник "Cooperation" у GCI 4.0 залишено в шкалі 1-7.
# Нормалізуємо його до 0-100 для сумісності з іншими даними 2017 та 2007.
# def normalize_2017(row):
#     val = row['raw_score']
#     if pd.isna(val): return np.nan
#     # Якщо в назві є (1-7) - нормалізуємо
#     if '(1-7)' in str(row['INDICATOR_LABEL']):
#         return ((val - 1) / 6) * 100
#     # Всі інші GCI 4.0 індикатори вже у 0-100, залишаємо як є
#     return val
#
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

print("\nФінальний панельний датафрейм GCI:")
print(gci)