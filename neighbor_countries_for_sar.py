import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from libpysal.weights import KNN
import geopandas as gpd  # Спробуємо, але зробимо fallback

print("\n" + "=" * 60)
print("--- ВІЗУАЛІЗАЦІЯ СУСІДСТВА (KNN CONNECTIVITY GRAPH) ---")
print("=" * 60)

# 1. Завантаження та Відновлення Координат
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')
except FileNotFoundError:
    print("❌ Файл не знайдено.")
    exit()

# Словник координат (для надійності)
coords_dict = {
    'AT': (47.51, 14.55), 'BE': (50.50, 4.46), 'BG': (42.73, 25.48), 'HR': (45.10, 15.20),
    'CY': (35.12, 33.42), 'CZ': (49.81, 15.47), 'DK': (56.26, 9.50), 'EE': (58.59, 25.01),
    'FI': (61.92, 25.74), 'FR': (46.22, 2.21), 'DE': (51.16, 10.45), 'GR': (39.07, 21.82),
    'HU': (47.16, 19.50), 'IE': (53.41, -8.24), 'IT': (41.87, 12.56), 'LV': (56.87, 24.60),
    'LT': (55.16, 23.88), 'LU': (49.81, 6.12), 'MT': (35.93, 14.37), 'NL': (52.13, 5.29),
    'PL': (51.91, 19.14), 'PT': (39.39, -8.22), 'RO': (45.94, 24.96), 'SK': (48.66, 19.69),
    'SI': (46.15, 14.99), 'ES': (40.46, -3.74), 'SE': (60.12, 18.64), 'UA': (48.37, 31.16),
    'GB': (55.37, -3.43)
}

# Додаємо координати
if 'Lat' not in df.columns:
    df['Lat'] = df['Country'].map(lambda x: coords_dict.get(x, (np.nan, np.nan))[0])
    df['Lon'] = df['Country'].map(lambda x: coords_dict.get(x, (np.nan, np.nan))[1])

# Фільтруємо ті самі країни, що й в моделі
cols = ['Country', 'Lat', 'Lon']
df_map = df[cols].dropna().reset_index(drop=True)

# 2. Побудова Матриці KNN
k_neighbors = 5
coords = list(zip(df_map['Lon'], df_map['Lat']))
w = KNN.from_array(np.array(coords), k=k_neighbors)

# 3. ВІЗУАЛІЗАЦІЯ
plt.figure(figsize=(12, 8))

# Спроба намалювати контур Європи для контексту
try:
    world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
    europe = world[(world.continent == 'Europe') & (world.name != "Russia")]
    europe = europe.cx[-15:40, 30:75]
    europe.plot(ax=plt.gca(), color='whitesmoke', edgecolor='lightgrey', zorder=1)
except:
    print("Geopandas background skipped (library not found or error). Plotting purely abstract graph.")

# Малюємо зв'язки (Edges)
# w.neighbors - це словник {id_країни: [id_сусіда1, id_сусіда2...]}
for i, neighbors in w.neighbors.items():
    origin_x, origin_y = df_map.iloc[i]['Lon'], df_map.iloc[i]['Lat']

    for neighbor_idx in neighbors:
        dest_x, dest_y = df_map.iloc[neighbor_idx]['Lon'], df_map.iloc[neighbor_idx]['Lat']

        # Малюємо лінію
        plt.plot([origin_x, dest_x], [origin_y, dest_y],
                 color='cornflowerblue', linewidth=0.8, alpha=0.4, zorder=2)

# Малюємо точки (Nodes)
plt.scatter(df_map['Lon'], df_map['Lat'], c='navy', s=80, zorder=3, edgecolors='white')

# Підписи
for _, row in df_map.iterrows():
    plt.text(row['Lon'], row['Lat'] + 0.4, row['Country'],
             fontsize=9, ha='center', fontweight='bold', color='black', zorder=4)

plt.title(f'KNN Connectivity Graph (k={k_neighbors})\nWho influences whom?', fontsize=14)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(False)  # Прибираємо сітку, щоб не заважала
plt.show()

print("\n--- ЯК ЧИТАТИ ЦЕЙ ГРАФІК ---")
print("1. Лінії показують, які країни модель вважає 'сусідами'.")
print("2. Перевірте острови (GB, CY, MT) - до кого вони 'причепилися'?")
print("   - Якщо Кіпр з'єднаний з Польщею (бо вона математично ближча, ніж Німеччина), це може вносити шум.")
print("3. Перевірте Україну (UA):")
print("   - Вона має бути з'єднана з PL, RO, SK, HU.")
print("   - Якщо вона з'єднана з кимось дивним (наприклад, GR або FI), це пояснює слабкий результат моделі.")