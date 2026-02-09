import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import silhouette_score

print("\n" + "=" * 60)
print("--- ЕТАП: КЛАСТЕРНИЙ АНАЛІЗ (POOLED COUNTRY-YEAR DATA) ---")
print("=" * 60)

# 1. Завантаження та Підготовка даних (Long Format)
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')
    print(f"✅ Дані завантажено: {df.shape}")
except FileNotFoundError:
    print("❌ Файл не знайдено.")
    exit()

# Список змінних (без суфіксів року, бо вони будуть динамічно підтягуватись)
# Увага: Фактори згуртованості (Participation, Bridging...) у нас статичні (один на хвилю),
# але економіка (GDP, Unemployment) змінюється щороку.
# Тому для кожного року ми беремо:
# - Економіку за цей рік
# - Соціологію (константа для періоду хвилі або змінна, якщо є динаміка)

data_for_clustering = []

print("Формування бази даних 'Країна-Рік'...")

for idx, row in df.iterrows():
    country = row['Country']
    year = int(row['Year'])

    # Унікальний ID спостереження
    obs_id = f"{country}_{year}"

    # Формуємо запис
    try:
        # Економічні змінні (змінюються щороку)
        gdp = row.get(f'GDP_PPP_{year}')
        gini = row.get(f'Gini_Index_{year}')
        unemp = row.get(f'Unemployment_{year}')

        # Соціальні змінні (в Master_Dataset вони зазвичай без суфікса року, бо це хвиля)
        # Якщо у вас вони мають рік, змініть на f'Participation_{year}'
        part = row.get('Participation')
        brid = row.get('Bridging')
        civic = row.get('Civic')
        link = row.get('Linking')
        link_std = row.get('Linking_std')

        # Перевірка на пропуски (тільки критичні)
        if pd.isna(gdp) or pd.isna(part) or pd.isna(link_std):
            continue

        item = {
            'ID': obs_id,
            'Country': country,
            'Year': year,
            'GDP_PPP': gdp,
            'Participation': part,
            'Bridging': brid,
            'Civic': civic,
            'Linking': link,
            'Linking_std': link_std,
            'Gini_Index': gini if pd.notna(gini) else df[f'Gini_Index_{year}'].mean(),  # Impute mean if missing
            'Unemployment': unemp if pd.notna(unemp) else df[f'Unemployment_{year}'].mean()
        }
        data_for_clustering.append(item)

    except KeyError as e:
        print(f"KeyError for {obs_id}: {e}")
        continue

df_clus = pd.DataFrame(data_for_clustering)
print(f"Сформовано {len(df_clus)} спостережень для кластеризації.")

# Список змінних для аналізу
vars_to_cluster = ['GDP_PPP', 'Participation', 'Bridging', 'Civic', 'Linking', 'Linking_std', 'Gini_Index',
                   'Unemployment']

# Зберігаємо ID для індексу
labels = df_clus['ID'].tolist()
X = df_clus[vars_to_cluster]

# ---------------------------------------------------------
# ТАБЛИЦЯ 1: ОПИСОВІ СТАТИСТИКИ (DESCRIPTIVE STATS)
# ---------------------------------------------------------
print("\n" + "="*60)
print("📊 ТАБЛИЦЯ 1: ОПИСОВІ СТАТИСТИКИ ЗМІННИХ")
print("="*60)

# Розрахунок статистик (Transposed для зручності читання)
# describe() дає count, mean, std, min, 25%, 50%, 75%, max
desc_stats = df_clus[vars_to_cluster].describe().T[['min', 'max', 'mean', 'std']]

# Округлення
desc_stats = desc_stats.round(3)

# Вивід у консоль
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
print(desc_stats)

# Збереження у CSV (для вставки у Word)
desc_stats.to_csv(r'D:\SC_GRP\git_clone\data\analysis\Descriptive_Stats_Before_Clustering.csv')
print("\n💾 Таблицю збережено у файл 'Descriptive_Stats_Before_Clustering.csv'")

# 2. Нормалізація (Standard Scaling)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=labels)

# 3. МЕТОД 1: ІЄРАРХІЧНА КЛАСТЕРИЗАЦІЯ (Dendrogram)
# Тут буде багато ліній, тому зробимо truncate_mode
print("\nПобудова Дендрограми...")
plt.figure(figsize=(15, 7))
linked = linkage(X_scaled, method='ward')

dendrogram(linked,
           orientation='top',
           labels=labels,
           distance_sort='descending',
           show_leaf_counts=True,
           leaf_rotation=90,
           leaf_font_size=8)

plt.title('Дендрограма Ієрархічної Кластеризації')
plt.xlabel('Країна-Рік')
plt.ylabel('Евклідова Відстань')
plt.axhline(y=5.5, color='r', linestyle='--')  # Поріг треба підбирати візуально під нові дані
plt.tight_layout()
plt.show()

# --- Вибір кількості кластерів (k) ---
last = linked[-15:, 2]
last_rev = last[::-1]
idxs = np.arange(1, len(last) + 1)

plt.figure(figsize=(8, 5))
plt.plot(idxs, last_rev, marker='o')
plt.title('Метод Ліктя')
plt.xlabel('Кількість кластерів')
plt.ylabel('Відстань')
plt.grid(True)
plt.show()

# Питаємо про k або ставимо фіксоване
# k = int(input("Введіть кількість кластерів (орієнтуйтесь на графік): "))
k = 4
print(f"\nОбрано k={k}")

hc = AgglomerativeClustering(n_clusters=k, linkage='ward')
df_clus['Cluster'] = hc.fit_predict(X_scaled)

# 4. K-MEANS (Optional Check)
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df_clus['Cluster_KMeans'] = kmeans.fit_predict(X_scaled)

# 5. ВІЗУАЛІЗАЦІЯ (PCA)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df_clus['PCA_1'] = X_pca[:, 0]
df_clus['PCA_2'] = X_pca[:, 1]

plt.figure(figsize=(12, 10))
# Розмальовуємо за кластерами, але форму маркера можна зробити за країною (якщо їх небагато)
sns.scatterplot(x='PCA_1', y='PCA_2', hue='Cluster', data=df_clus,
                palette='viridis', s=150, style='Cluster_KMeans')
                # style='Country' if len(df_clus['Country'].unique()) < 10 else None)

# ---------------------------------------------------------
# ВІЗУАЛІЗАЦІЯ ПІДПИСІВ (ВСІ ТОЧКИ)
# ---------------------------------------------------------

# Проходимо по кожному рядку в датафреймі
for i in range(len(df_clus)):
    # Координати точки
    x = df_clus['PCA_1'].iloc[i]
    y = df_clus['PCA_2'].iloc[i]

    # Отримуємо текст ID (наприклад "UA_2019")
    original_label = str(df_clus['ID'].iloc[i])

    # Форматуємо у вигляд "UA - 2019"
    # formatted_label = original_label.replace('_', ' - ')

    # Виводимо текст
    # x + 0.02, y + 0.02 - невелике зміщення, щоб напис не перекривав точку
    plt.text(x + 0.08, y + 0.04, original_label, fontsize=7, alpha=0.75)

plt.title('Візуалізація кластерів (PCA-проєкція):\nзіставлення ієрархічного методу (колір) та k-середніх (форма)')
plt.xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]:.1%} варіації)')
plt.ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]:.1%} варіації)')
plt.grid(True)
plt.show()

# 6. АНАЛІЗ ПРОФІЛІВ
cluster_profiles = df_clus.groupby('Cluster')[vars_to_cluster].mean()
profile_norm = (cluster_profiles - df_clus[vars_to_cluster].mean()) / df_clus[vars_to_cluster].std()

plt.figure(figsize=(12, 3))
sns.heatmap(profile_norm, annot=True, cmap='RdBu_r', center=0)
plt.title('Профілі Кластерів (Нормалізовані Z-Scores)')
plt.show()

# ---------------------------------------------------------
# ТАБЛИЦЯ 2: ХАРАКТЕРИСТИКА КЛАСТЕРІВ (CLUSTER MEANS)
# ---------------------------------------------------------
print("\n" + "="*60)
print("📊 ТАБЛИЦЯ 2: СЕРЕДНІ ЗНАЧЕННЯ ПОКАЗНИКІВ У КЛАСТЕРАХ")
print("="*60)

# 1. Групуємо за номером кластера і рахуємо середнє
# Переконайтесь, що колонка з кластерами називається 'Cluster' (або 'Cluster_Hierarchical')
cluster_col = 'Cluster' if 'Cluster' in df_clus.columns else 'Cluster_Hierarchical'

cluster_means = df_clus.groupby(cluster_col)[vars_to_cluster].mean()

# 2. Додаємо кількість спостережень (Count) у кожному кластері
cluster_counts = df_clus[cluster_col].value_counts().sort_index()
cluster_means.insert(0, 'N_Obs', cluster_counts) # Вставляємо колонку N на початок

# 3. Округлення
cluster_means = cluster_means.round(3)

# 4. Вивід
print(cluster_means)

# 5. Збереження
cluster_means.to_csv(r'D:\SC_GRP\git_clone\data\analysis\Cluster_Profiles_Means.csv')
print("\n💾 Таблицю профілів збережено у файл 'Cluster_Profiles_Means.csv'")

# --- ШВИДКА ІНТЕРПРЕТАЦІЯ ДЛЯ ВАС ---
print("\n--- ЕКСПРЕС-АНАЛІЗ ---")
for i in cluster_means.index:
    # Знаходимо максимальний показник кластера (щоб зрозуміти його "фішку")
    # Виключаємо колонку N_Obs з пошуку максимуму
    row_vals = cluster_means.loc[i, vars_to_cluster]
    max_var = row_vals.idxmax()
    min_var = row_vals.idxmin()
    print(f"Кластер {i}: Виділяється високим '{max_var}' та низьким '{min_var}'")
##############################################################################################

# 7. ТРАЄКТОРІЇ КРАЇН (АНАЛІЗ ДИНАМІКИ)
# Перевіримо, чи змінювали країни кластер
print("\n--- ДИНАМІКА КЛАСТЕРІВ (СТАБІЛЬНІСТЬ) ---")
crosstab = pd.crosstab(df_clus['Country'], df_clus['Cluster'])
print(crosstab)

# Збереження
df_clus.to_csv(r'D:\SC_GRP\git_clone\data\analysis\Clustering_Results_Pooled.csv', index=False)
print("\nРезультати збережено.")