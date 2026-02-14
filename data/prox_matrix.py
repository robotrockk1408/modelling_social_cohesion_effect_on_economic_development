import pandas as pd
import numpy as np
import os

print("Current working directory:", os.getcwd())

# ==========================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ==========================================
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')
    print("✅ CSV файл завантажено.")
except FileNotFoundError:
    print("❌ Файл не знайдено. Перевірте шлях.")
    exit()

# ==========================================
# 2. ВИЗНАЧЕННЯ ГЕОГРАФІЇ (Словник кордонів)
# ==========================================
# Формат: 'Країна': ['Сусіди']
# Важливо: Матриця має бути симетричною! Якщо А сусідить з Б, Б має сусідити з А.

borders = {
    'Austria': ['Czechia', 'Germany', 'Hungary', 'Italy', 'Slovenia', 'Slovak Republic'],
    'Belgium': ['France', 'Germany', 'Luxembourg', 'Netherlands'],
    'Bulgaria': ['Greece', 'Romania'],
    'Czechia': ['Austria', 'Germany', 'Poland', 'Slovak Republic'],
    'Germany': ['Austria', 'Belgium', 'Czechia', 'Denmark', 'France', 'Luxembourg', 'Netherlands', 'Poland'],
    'Denmark': ['Germany', 'Sweden'],  # Sweden via Øresund Bridge
    'Spain': ['France', 'Portugal'],
    'Estonia': ['Latvia'],
    'Finland': ['Norway', 'Sweden'],
    'France': ['Belgium', 'Germany', 'Italy', 'Luxembourg', 'Spain'],
    'Greece': ['Bulgaria'],
    'Croatia': ['Hungary', 'Slovenia'],
    'Hungary': ['Austria', 'Croatia', 'Romania', 'Slovak Republic', 'Slovenia', 'Ukraine'],  # + Ukraine
    'Ireland': [],  # Island
    'Italy': ['Austria', 'France', 'Slovenia'],
    'Lithuania': ['Latvia', 'Poland'],
    'Luxembourg': ['Belgium', 'France', 'Germany'],
    'Latvia': ['Estonia', 'Lithuania'],
    'Netherlands': ['Belgium', 'Germany'],
    'Norway': ['Finland', 'Sweden'],
    'Poland': ['Czechia', 'Germany', 'Lithuania', 'Slovak Republic', 'Ukraine'],  # + Ukraine
    'Portugal': ['Spain'],
    'Romania': ['Bulgaria', 'Hungary', 'Ukraine'],  # + Ukraine
    'Slovak Republic': ['Austria', 'Czechia', 'Hungary', 'Poland', 'Ukraine'],  # + Ukraine
    'Slovenia': ['Austria', 'Croatia', 'Hungary', 'Italy'],
    'Sweden': ['Denmark', 'Finland', 'Norway'],
    'Ukraine': ['Hungary', 'Poland', 'Romania', 'Slovak Republic']  # + Neighbors
}

# ==========================================
# 3. УНІФІКАЦІЯ НАЗВ КРАЇН
# ==========================================
# Часто в CSV коди (AT, DE), а в словнику повні назви (Austria, Germany).
# Треба їх звести до спільного знаменника (повних назв).

iso_to_name = {
    'AT': 'Austria', 'BE': 'Belgium', 'BG': 'Bulgaria', 'CZ': 'Czechia',
    'DE': 'Germany', 'DK': 'Denmark', 'EE': 'Estonia', 'ES': 'Spain',
    'FI': 'Finland', 'FR': 'France', 'GR': 'Greece', 'HR': 'Croatia',
    'HU': 'Hungary', 'IE': 'Ireland', 'IT': 'Italy', 'LT': 'Lithuania',
    'LU': 'Luxembourg', 'LV': 'Latvia', 'MT': 'Malta', 'NL': 'Netherlands',
    'PL': 'Poland', 'PT': 'Portugal', 'RO': 'Romania', 'SE': 'Sweden',
    'SI': 'Slovenia', 'SK': 'Slovak Republic', 'UK': 'United Kingdom',
    'UA': 'Ukraine', 'NO': 'Norway', 'CY': 'Cyprus'
}

# Отримуємо унікальні країни з CSV
raw_countries = df["Country"].unique()
print(f"Країни в CSV (сирі): {raw_countries}")

# Конвертуємо коди в повні назви
countries_clean = []
for c in raw_countries:
    # Якщо це код (2 літери), переводимо. Якщо вже повна назва - залишаємо.
    if len(str(c)) == 2 and c in iso_to_name:
        countries_clean.append(iso_to_name[c])
    elif c in borders:
        countries_clean.append(c)
    else:
        print(f"⚠️ Пропущено (немає в мапі або словнику): {c}")

# Знаходимо перетин: країни, які є І в даних, І в нашій географічній карті
valid_countries = sorted(list(set(countries_clean).intersection(set(borders.keys()))))

print(f"\nКраїни для матриці ваг ({len(valid_countries)}):")
print(valid_countries)

if 'Ukraine' not in valid_countries:
    print("\n❌ УВАГА: Україна відсутня у фінальному списку! Перевірте, чи є код 'UA' у вхідному CSV.")

# ==========================================
# 4. ПОБУДОВА МАТРИЦІ ВАГ (W)
# ==========================================
n = len(valid_countries)
W = np.zeros((n, n))

# Створюємо DataFrame для зручності (щоб індекси були назвами країн)
W_df = pd.DataFrame(W, index=valid_countries, columns=valid_countries, dtype=int)

for country_i in valid_countries:
    # Отримуємо список сусідів з нашого словника
    neighbors = borders.get(country_i, [])

    for country_j in valid_countries:
        if country_i != country_j:
            # Якщо країна J є в списку сусідів країни I -> ставимо 1
            if country_j in neighbors:
                W_df.loc[country_i, country_j] = 1

# Конвертуємо назад в numpy для перевірок
W = W_df.values

print("\nSpatial Weights Matrix (W) generated.")
print(f"Shape: {W_df.shape}")

# ==========================================
# 5. ПЕРЕВІРКА СИМЕТРІЇ
# ==========================================
is_symmetric = np.allclose(W, W.T)
print(f"Matrix is symmetric: {is_symmetric}")

if not is_symmetric:
    print("\n❌ ПОМИЛКА: Матриця несиметрична! Перевірте словник 'borders':")
    for i in range(n):
        for j in range(i + 1, n):
            if W[i, j] != W[j, i]:
                c1 = valid_countries[i]
                c2 = valid_countries[j]
                print(f"  {c1} -> {c2}: {W[i, j]}, АЛЕ {c2} -> {c1}: {W[j, i]}")

# ==========================================
# 6. СТАНДАРТИЗАЦІЯ ТА ЗБЕРЕЖЕННЯ
# ==========================================

# Кількість сусідів
neighbors_count = W_df.sum(axis=1)

# Row-standardization (ваги в рядку сумуються до 1)
W_row_std_df = W_df.div(W_df.sum(axis=1), axis=0).fillna(0)

print("\nЗбереження файлів...")
output_dir = r'D:\SC_GRP\git_clone\data\analysis'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Зберігаємо CSV (з назвами країн в заголовках - це важливо для читання pandas)
W_df.to_csv(os.path.join(output_dir, 'spatial_weights_binary.csv'))
W_row_std_df.to_csv(os.path.join(output_dir, 'spatial_weights_row_standardized.csv'))

# Зберігаємо NPY (для швидкого завантаження в Python)
np.save(os.path.join(output_dir, 'spatial_weights_W.npy'), W)
np.save(os.path.join(output_dir, 'spatial_weights_W_row_std.npy'), W_row_std_df.values)

print("\n✅ Успішно збережено:")
print(f"1. {os.path.join(output_dir, 'spatial_weights_binary.csv')}")
print(f"2. {os.path.join(output_dir, 'spatial_weights_row_standardized.csv')}")

# Summary
print("\n" + "=" * 80)
print("ПІДСУМОК:")
print(f"Всього країн: {n}")
print(f"Всього кордонів: {int(W.sum() / 2)}")
if 'Ukraine' in W_df.index:
    ua_neighbors = W_df.loc['Ukraine'][W_df.loc['Ukraine'] == 1].index.tolist()
    print(f"Сусіди України в матриці: {ua_neighbors}")
else:
    print("Україна не потрапила в матрицю (перевірте вхідні дані).")