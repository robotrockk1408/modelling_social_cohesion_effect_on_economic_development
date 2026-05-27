import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import plotly.graph_objects as go
import geopandas as gpd

# Налаштування академічного стилю візуалізації
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif'})

DATA_DIR = "data/analysis_ch_3"
MASTER_FILE = os.path.join(DATA_DIR, "master_spatial_cluster_dataset_mesolevel_3_2.csv")

# Шлях до вашого ГІС-пакету geoBoundaries
SHAPEFILE_DIR = "data/shapefiles_3_2"
SHAPEFILE_PATH = os.path.join(SHAPEFILE_DIR, "ukr_admin1.shp")

# ==========================================
# 1. ПІДГОТОВКА 7-ВИМІРНОЇ ПАНЕЛІ ДАНИХ
# ==========================================
print("Консолідація даних для багатовимірної кластеризації...")
df = pd.read_csv(MASTER_FILE)

max_crime = max(df['crime_2021'].max(), df['crime_2024'].max())
df['crime_inv_2021'] = max_crime - df['crime_2021']
df['crime_inv_2024'] = max_crime - df['crime_2024']

vars_2021 = ['coop_2021', 'tol_2021', 'vol_per_10k_emp_2021', 'crime_inv_2021', 'inv_per_emp_2021', 'prof_per_emp_2021',
             'inno_per_10k_emp_2020']
vars_2024 = ['coop_2024', 'tol_2024', 'vol_per_10k_emp_2024', 'crime_inv_2024', 'inv_per_emp_2024', 'prof_per_emp_2024',
             'inno_per_10k_emp_2024']

df_21 = df[['Регіон'] + vars_2021].copy()
df_21.columns = ['Регіон', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']
df_21['Year'] = 2021

df_24 = df[['Регіон'] + vars_2024].copy()
df_24.columns = ['Регіон', 'coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']
df_24['Year'] = 2024

panel_df = pd.concat([df_21, df_24], ignore_index=True).dropna().copy()

# ==========================================
# 2. АЛГОРИТМ K-MEANS
# ==========================================
print("Виконання алгоритму K-Means у 7-вимірному просторі...")
features = ['coop', 'tol', 'vol', 'crime', 'inv', 'prof', 'inno']

scaler = StandardScaler()
scaled_features = scaler.fit_transform(panel_df[features])

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
panel_df['Cluster_ID'] = kmeans.fit_predict(scaled_features)

# ==========================================
# 3. СТІЙКА ТОПОЛОГІЯ ТА ВЕРИФІКОВАНЕ НАЙМЕНУВАННЯ
# ==========================================
centroids_scaled = pd.DataFrame(kmeans.cluster_centers_, columns=features)
centroids_scaled['Cluster_ID'] = range(4)

centroids_scaled['Soc_Score'] = centroids_scaled[['coop', 'tol', 'vol', 'crime']].sum(axis=1)
centroids_scaled['Econ_Score'] = centroids_scaled[['inv', 'prof', 'inno']].sum(axis=1)

centroids_sorted = centroids_scaled.sort_values('Soc_Score')

left_side = centroids_sorted.head(2).sort_values('Econ_Score')
id_low_low = int(left_side.iloc[0]['Cluster_ID'])
id_low_high = int(left_side.iloc[1]['Cluster_ID'])

right_side = centroids_sorted.tail(2).sort_values('Econ_Score')
id_high_low = int(right_side.iloc[0]['Cluster_ID'])
id_high_high = int(right_side.iloc[1]['Cluster_ID'])

cluster_names = {
    id_high_high: "Системна стійкість",
    id_low_high: "Економічний прагматизм",
    id_high_low: "Гуманітарна мобілізація",
    id_low_low: "Пастка виживання"
}

cluster_colors = {
    "Системна стійкість": "#2ecc71",  # Зелений
    "Економічний прагматизм": "#3498db",  # Синій
    "Гуманітарна мобілізація": "#f39c12",  # Помаранчевий
    "Пастка виживання": "#e74c3c"  # Червоний
}

panel_df['Cluster_Name'] = panel_df['Cluster_ID'].map(cluster_names)

# ==========================================
# 4. ВІЗУАЛІЗАЦІЯ 1: РАДАРНА ДІАГРАМА
# ==========================================
print("Генерація радарної діаграми центроїдів...")
categories = ['Співпраця', 'Толерантність', 'Волонтерство', 'Безпека', 'Інвестиції', 'Прибуток', 'Інновації']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

raw_values = centroids_scaled[features].values
ymin = np.floor(raw_values.min() - 0.5)
ymax = np.ceil(raw_values.max() + 0.5)

for _, row in centroids_scaled.iterrows():
    c_id = int(row['Cluster_ID'])
    name = cluster_names[c_id]
    color = cluster_colors[name]

    values = row[features].values.flatten().tolist()
    values += values[:1]

    ax.plot(angles, values, linewidth=2.5, linestyle='solid', label=name, color=color)
    ax.fill(angles, values, color=color, alpha=0.08)

plt.xticks(angles[:-1], categories, size=11, fontweight='bold')
ax.set_rlabel_position(0)

grid_ticks = np.arange(ymin, ymax + 0.5, 1.0)
plt.yticks(grid_ticks, [str(t) for t in grid_ticks], color="grey", size=9)
plt.ylim(ymin, ymax)

plt.title('Багатовимірна анатомія кластерів стійкості (Позачасові архетипи)', size=14, fontweight='bold', y=1.12)
plt.suptitle('Графік демонструє універсальні профілі центроїдів, між якими мігрують регіони', size=11, color='dimgrey',
             y=0.95)
plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=True)

plot_path_radar = os.path.join(DATA_DIR, "cluster_radar_chart.png")
plt.savefig(plot_path_radar, dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# 5. ВІЗУАЛІЗАЦІЯ 2: ДІАГРАМА САНКІ
# ==========================================
print("Генерація діаграми Санкі...")
res_2021 = panel_df[panel_df['Year'] == 2021][['Регіон', 'Cluster_Name']].rename(columns={'Cluster_Name': 'Source'})
res_2024 = panel_df[panel_df['Year'] == 2024][['Регіон', 'Cluster_Name']].rename(columns={'Cluster_Name': 'Target'})
transitions = res_2021.merge(res_2024, on='Регіон', how='inner')

labels = ["Системна стійкість", "Економічний прагматизм", "Гуманітарна мобілізація", "Пастка виживання"]
node_indices = {name: i for i, name in enumerate(labels)}

all_labels = [f"{l} (2021)" for l in labels] + [f"{l} (2024)" for l in labels]
node_colors = [cluster_colors[l] for l in labels] * 2

flow_counts = transitions.groupby(['Source', 'Target']).size().reset_index(name='Value')
src_ids = [node_indices[src] for src in flow_counts['Source']]
tgt_ids = [node_indices[tgt] + 4 for tgt in flow_counts['Target']]
values = flow_counts['Value'].tolist()

fig_sankey = go.Figure(data=[go.Sankey(
    node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5), label=all_labels, color=node_colors),
    link=dict(source=src_ids, target=tgt_ids, value=values, color="rgba(200, 200, 200, 0.4)")
)])

fig_sankey.update_layout(title_text="Кібернетичні фазові переходи регіонів України (2021 vs 2024)", font_size=12)
plot_path_sankey = os.path.join(DATA_DIR, "cluster_sankey_diagram.html")
fig_sankey.write_html(plot_path_sankey)

# ==========================================
# 6. ВІЗУАЛІЗАЦІЯ 3: ГЕОГРАФІЧНА КАРТОГРАМА
# ==========================================
print(f"Перевірка наявності компонентів ГІС у {SHAPEFILE_DIR}...")


def map_shape_to_std(shape_name):
    """Універсальний парсер: розпізнає транслітерацію (geoBoundaries) та кирилицю (OCHA)"""
    if pd.isna(shape_name): return None
    s = str(shape_name).lower()
    if 'vin' in s or 'вінн' in s: return 'Вінницька'
    if 'vol' in s or 'волин' in s: return 'Волинська'
    if 'dnip' in s or 'дніп' in s: return 'Дніпропетровська'
    if 'don' in s or 'доне' in s: return 'Донецька'
    if 'zhy' in s or 'жит' in s: return 'Житомирська'
    if 'zak' in s or 'зак' in s: return 'Закарпатська'
    if 'zap' in s or 'зап' in s: return 'Запорізька'
    if 'ivan' in s or 'іван' in s: return 'Івано-Франківська'
    if 'kir' in s or 'кір' in s or 'krov' in s or 'kropyv' in s: return 'Кіровоградська'
    if 'lug' in s or 'luh' in s or 'луг' in s: return 'Луганська'
    if 'lvi' in s or 'льв' in s: return 'Львівська'
    if 'myk' in s or 'мик' in s: return 'Миколаївська'
    if 'ode' in s or 'оде' in s: return 'Одеська'
    if 'pol' in s or 'пол' in s: return 'Полтавська'
    if 'riv' in s or 'рів' in s: return 'Рівненська'
    if 'sum' in s or 'сум' in s: return 'Сумська'
    if 'ter' in s or 'тер' in s: return 'Тернопільська'
    if 'kha' in s or 'хар' in s: return 'Харківська'
    if 'khe' in s or 'хер' in s: return 'Херсонська'
    if 'khm' in s or 'хме' in s: return 'Хмельницька'
    if 'che' in s and 'kas' in s or 'черка' in s: return 'Черкаська'
    if 'che' in s and 'niv' in s or 'чернів' in s: return 'Чернівецька'
    if 'che' in s and 'nih' in s or 'черніг' in s: return 'Чернігівська'
    if 'kyiv' in s or 'kiev' in s or 'київ' in s: return 'Київ та Київська область'
    return None


try:
    gdf = gpd.read_file(SHAPEFILE_PATH)
    print("ГІС-пакет верифіковано. Малювання картограм...")

    # Автоматично шукаємо колонку з назвами
    name_col = None
    for col in ['shapeName', 'ADM1_UA', 'NAME_1', 'name']:
        if col in gdf.columns:
            name_col = col
            break
    if not name_col: name_col = gdf.columns[0]

    # Застосовуємо парсер
    gdf['Регіон'] = gdf[name_col].apply(map_shape_to_std)

    map_2021 = gdf.merge(panel_df[panel_df['Year'] == 2021], on='Регіон', how='left')
    map_2024 = gdf.merge(panel_df[panel_df['Year'] == 2024], on='Регіон', how='left')

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle('Просторова трансформація системної стійкості регіонів України (Мезорівень)', fontsize=15,
                 fontweight='bold')

    # ПІДГОТОВКА КОЛЬОРІВ (Заміна NaN на сірий)
    colors_2021 = map_2021['Cluster_Name'].map(cluster_colors).fillna('lightgrey')
    colors_2024 = map_2024['Cluster_Name'].map(cluster_colors).fillna('lightgrey')

    # Шаблон 2021
    map_2021.plot(ax=axes[0], color=colors_2021, edgecolor='black', linewidth=0.4)
    axes[0].set_title('Довоєнний стан ($t_0$: 2021)', fontsize=13)
    axes[0].axis('off')

    # Шаблон 2024
    map_2024.plot(ax=axes[1], color=colors_2024, edgecolor='black', linewidth=0.4)
    axes[1].set_title('Умови воєнного шоку ($t_1$: 2024)', fontsize=13)
    axes[1].axis('off')

    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=12) for c in
               cluster_colors.values()]
    # Додаємо елемент легенди для територій без даних
    handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgrey', markersize=12))

    labels_legend = list(cluster_colors.keys()) + ["Немає даних / Тимчасово окуповані"]

    fig.legend(handles, labels_legend, loc='lower center', ncol=3, fontsize=11, bbox_to_anchor=(0.5, 0.05),
               frameon=True)

    plot_path_map = os.path.join(DATA_DIR, "cluster_geographic_maps.png")
    plt.savefig(plot_path_map, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Картограми успішно згенеровано: {plot_path_map}")

except Exception as e:
    print(f"\n[ПОМИЛКА ГІС] Не вдалося побудувати карту. Причина: {e}")

# Експорт фінальної таблиці
output_csv = os.path.join(DATA_DIR, "final_cluster_migration_results.csv")
panel_df[['Регіон', 'Year', 'Cluster_Name']].to_csv(output_csv, index=False, encoding='utf-8-sig')
print(f"Базу результатів для аналізу збережено: {output_csv}")