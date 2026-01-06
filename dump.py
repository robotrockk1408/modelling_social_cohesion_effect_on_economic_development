import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

### Крок 1. Фільтрація та обробка пропущених значень (Handling Missing Data)
# 1. Завантаження (тільки потрібні колонки)
# Q46-Q56 - це часто довіра, Q6-Q9 - сім'я тощо. Вставте свої коди.
cols_to_keep = (['cntry_AN', 'year', 'in_study', 'A002', 'A165', 'A124_02', 'A124_06',
                'F118', 'G006', 'E069_06', 'E069_07', 'E069_12', 'E069_17', 'E069_11',
                'A004', 'E023', 'E025'])
df = pd.read_csv(r'D:\SC_GRP\git_clone\data\raw\EVS_WVS_Joint_v5.0_filtered.csv',
                 usecols=cols_to_keep,
                 sep=';',
                 encoding='latin-1')

# 2. Фільтрація країн (ЄС + Україна)
# target_countries = ['UA', 'DE', 'PL', 'FR', 'ES'] # Додайте всі коди
# df = df[df['B_COUNTRY_ALPHA'].isin(target_countries)]

# Фільтруємо за умовою in_study == 1
df = df[df['in_study'] == 1]

# 3. Обробка "сміттєвих" кодів WVS
# У WVS негативні значення - це зазвичай missing values
df[cols_to_keep] = df[cols_to_keep].replace([-1, -2, -3, -4, -5], np.nan)

print(df.shape)
# 4. Видалення рядків з великою кількістю пропусків
# Якщо респондент не відповів на половину питань - він нам не потрібен
df.dropna(thresh=len(cols_to_keep)*0.7, inplace=True)

print(df.head())
print(df.shape)