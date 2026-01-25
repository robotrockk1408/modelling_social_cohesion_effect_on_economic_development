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
print("--- ЕТАП: КЛАСТЕРНИЙ АНАЛІЗ (HIERARCHICAL vs K-MEANS) ---")
print("=" * 60)

# 1. Завантаження та Підготовка
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')

    # Вибираємо рік (останній стабільний)
    target_year = 2019
    print(f"Аналіз для року: {target_year}")

    # Вибираємо змінні для кластеризації (Наш "Коктейль Молотова")
    # Економіка + Згуртованість + Соціальна напруга

    # Перевіряємо точні назви колонок (можуть відрізнятись суфіксами)
    # Зверніть увагу на точні назви у вашому CSV!
    vars_to_cluster = [
        f'GDP_PPP_{target_year}',  # Багатство
        'Participation',  # Активність (SEM factor)
        'Connectedness_std',  # Поляризація (SEM factor std)
        f'Gini_Index_{target_year}',  # Нерівність
        f'Unemployment_{target_year}'  # Соціальна стабільність
    ]

    # Якщо якихось змінних немає (наприклад, Gini за 2019 ще немає),
    # спробуємо взяти середнє за 2015-2019 або просто пропустимо.
    # Для простоти зараз беремо ті, що точно є або без року (фактори).

    # Очищуємо від пропусків
    df_clus = df[['Country'] + [c for c in vars_to_cluster if c in df.columns]].dropna()

    # Зберігаємо країни в індекс для красивих графіків
    countries = df_clus['Country'].tolist()
    X = df_clus.drop(columns=['Country'])

    print(f"Змінні для аналізу: {list(X.columns)}")
    print(f"Кількість країн у вибірці: {len(X)}")

except FileNotFoundError:
    print("❌ Спочатку виконайте попередній скрипт генерації даних.")
    exit()

# 2. Нормалізація (Standard Scaling) - ОБОВ'ЯЗКОВО
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=countries)

# 3. МЕТОД 1: ІЄРАРХІЧНА КЛАСТЕРИЗАЦІЯ (Dendrogram)
print("\nПобудова Дендрограми...")
plt.figure(figsize=(12, 6))
# 'ward' linkage minimizes variance within clusters
linked = linkage(X_scaled, method='ward')

dendrogram(linked,
           orientation='top',
           labels=countries,
           distance_sort='descending',
           show_leaf_counts=True)

plt.title(f'Hierarchical Clustering Dendrogram (Ward Linkage) - {target_year}')
plt.xlabel('Country')
plt.ylabel('Euclidean Distance')
plt.axhline(y=7, color='r', linestyle='--')  # Приблизна лінія відсікання (налаштуйте під графік)
plt.show()

# --- Вибір кількості кластерів (k) ---
# Дивлячись на дендрограму, ми вирішуємо, де "різати".
# Зазвичай це 3 або 4 для Європи. Давайте спробуємо 4.
k = 4
print(f"\nПрийнята кількість кластерів: k={k}")

# Застосовуємо Ієрархічну
hc = AgglomerativeClustering(n_clusters=k, linkage='ward')
df_clus['Cluster_Hierarchical'] = hc.fit_predict(X_scaled)

# 4. МЕТОД 2: K-MEANS
print("Запуск K-Means...")
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df_clus['Cluster_KMeans'] = kmeans.fit_predict(X_scaled)

# 5. ВІЗУАЛІЗАЦІЯ (PCA - 2D Projection)
# Ми стискаємо 5 вимірів у 2, щоб побачити кластери на екрані
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df_clus['PCA_1'] = X_pca[:, 0]
df_clus['PCA_2'] = X_pca[:, 1]

plt.figure(figsize=(10, 8))
sns.scatterplot(x='PCA_1', y='PCA_2', hue='Cluster_Hierarchical', style='Cluster_KMeans', data=df_clus,
                palette='viridis', s=150)

# Додаємо підписи країн
for i, txt in enumerate(countries):
    plt.annotate(txt, (df_clus['PCA_1'].iloc[i] + 0.1, df_clus['PCA_2'].iloc[i]))

plt.title('Clusters Visualization (PCA Projection)\nColor=Hierarchical, Shape=KMeans')
plt.xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
plt.ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.grid(True)
plt.show()

# 6. АНАЛІЗ ПРОФІЛІВ КЛАСТЕРІВ (Хто є хто?)
# Ми рахуємо середні значення показників для кожного кластеру
cluster_profiles = df_clus.groupby('Cluster_Hierarchical')[vars_to_cluster].mean()

# Нормалізуємо профілі для красивої теплокарти (порівняння з середнім по Європі)
profile_norm = (cluster_profiles - df_clus[vars_to_cluster].mean()) / df_clus[vars_to_cluster].std()

plt.figure(figsize=(10, 5))
sns.heatmap(profile_norm, annot=True, cmap='RdBu', center=0)
plt.title('Cluster Profiles (Z-Scores)\nRed = Above Average, Blue = Below Average')
plt.show()

# 7. Експорт результатів
print("\nСклад кластерів (Hierarchical):")
for i in range(k):
    members = df_clus[df_clus['Cluster_Hierarchical'] == i]['Country'].values
    print(f"Cluster {i}: {members}")

output_path = r'D:\SC_GRP\git_clone\data\analysis\Clustering_Results.csv'
df_clus.to_csv(output_path)
print(f"\n💾 Результати збережено: {output_path}")

# 8. Перевірка збігу методів
match_rate = np.mean(df_clus['Cluster_Hierarchical'] == df_clus['Cluster_KMeans'])
# Увага: номери кластерів (0,1,2...) можуть не збігатися (кластер 0 в HC може бути кластером 2 в KM).
# Але ми подивимось на графік.