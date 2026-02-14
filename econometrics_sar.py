import pandas as pd
import numpy as np
import libpysal
from spreg import ML_Lag
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "=" * 80)
print("--- ФІНАЛЬНИЙ ЕТАП: SAR МОДЕЛЬ (CLEAN MATRIX) ---")
print("=" * 80)

# ==========================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ==========================================
try:
    DATA_PATH = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
    WEIGHTS_PATH = r'D:\SC_GRP\git_clone\data\analysis\spatial_weights_row_standardized.csv'

    df_master = pd.read_csv(DATA_PATH)
    w_df = pd.read_csv(WEIGHTS_PATH)

    w_df.rename(columns={'Unnamed: 0': 'Country_Name'}, inplace=True)
    w_df.set_index('Country_Name', inplace=True)

    # --- ВИПРАВЛЕННЯ: ЧИСТКА МАТРИЦІ ВІД ОСТРОВІВ ОДРАЗУ ---
    # Видаляємо Ірландію, Мальту, Кіпр та Британію з матриці ваг, якщо вони там є
    islands_to_drop = ['Ireland', 'Malta', 'Cyprus', 'United Kingdom', 'Iceland', 'Estonia', 'Latvia', 'Ukraine']
    existing_islands = [c for c in islands_to_drop if c in w_df.index]

    if existing_islands:
        print(f"🧹 Видаляємо острови з матриці ваг: {existing_islands}")
        w_df = w_df.drop(index=existing_islands, columns=existing_islands)
    # -------------------------------------------------------

    print("✅ Файли успішно завантажено та почищено.")
    print(f"   - Дані: {len(df_master)} рядків")
    print(f"   - Матриця сусідів: {len(w_df)} країн")

except FileNotFoundError as e:
    print(f"❌ Критична помилка: Файл не знайдено ({e})")
    exit()

# ==========================================
# 2. ПІДГОТОВКА ТА ОЧИЩЕННЯ
# ==========================================

# Словник назв
iso2_to_wb_name = {
    'UA': 'Ukraine', 'DE': 'Germany', 'PL': 'Poland', 'CZ': 'Czechia',
    'SK': 'Slovak Republic', 'HU': 'Hungary', 'RO': 'Romania', 'SE': 'Sweden',
    'NL': 'Netherlands', 'DK': 'Denmark', 'FR': 'France', 'ES': 'Spain',
    'IT': 'Italy', 'PT': 'Portugal', 'BG': 'Bulgaria', 'HR': 'Croatia',
    'SI': 'Slovenia', 'AT': 'Austria', 'BE': 'Belgium', 'CY': 'Cyprus',
    'EE': 'Estonia', 'FI': 'Finland', 'IE': 'Ireland', 'LV': 'Latvia',
    'LT': 'Lithuania', 'LU': 'Luxembourg', 'MT': 'Malta', 'GB': 'United Kingdom',
    'GR': 'Greece'
}

if 'WB_Name' not in df_master.columns:
    df_master['WB_Name'] = df_master['Country'].map(iso2_to_wb_name)

# --- МАНУАЛЬНЕ ВИКЛЮЧЕННЯ З ДАНИХ ---
# Також видаляємо їх з датафрейму, щоб не було спроб матчингу
df_master = df_master[~df_master['WB_Name'].isin(islands_to_drop)]

# --- АГРЕГАЦІЯ ДАНИХ (СЕРЕДНЄ) ---
print("\n[Aggregation] Згортання панельних даних...")
start_year = 2017
end_year = 2022
col_start = f'GDP_PPP_{start_year}'
col_end = f'GDP_PPP_{end_year}'
factors_to_test = ['Bridging', 'Participation', 'Civic', 'Linking', 'Linking_std']

agg_rules = {col_start: 'first', col_end: 'first'}
for fac in factors_to_test:
    if fac in df_master.columns:
        agg_rules[fac] = 'mean'

df_unique = df_master.groupby('WB_Name').agg(agg_rules).reset_index()
print(f"   ✅ Дані згорнуто. Унікальних країн: {len(df_unique)}")

# ==========================================
# 3. СИНХРОНІЗАЦІЯ ДАНИХ І МАТРИЦІ
# ==========================================

common_countries = list(set(df_unique['WB_Name']).intersection(set(w_df.index)))
common_countries.sort()

# Фінальна перевірка на зв'язність
w_temp_df = w_df.loc[common_countries, common_countries]
w_temp = libpysal.weights.full2W(w_temp_df.values, ids=w_temp_df.index.tolist())

# Перевірка на disconnected components
if w_temp.n_components > 1:
    print(f"\n⚠️ УВАГА: Матриця все ще розірвана на {w_temp.n_components} частин!")
    print("   Це може впливати на результати (острови або кластери без зв'язку).")
    # Тут можна додати логіку видалення менших компонент, але поки просто попередимо.

if len(common_countries) < 10:
    print(f"❌ Помилка: Замало країн ({len(common_countries)}).")
    exit()

# Фінальна вибірка
df_final = df_unique.set_index('WB_Name').loc[common_countries].reset_index()
w_final_df = w_df.loc[common_countries, common_countries]

# Матриця ваг
w = libpysal.weights.full2W(w_final_df.values, ids=w_final_df.index.tolist())
w.transform = 'r'

print(f"\n[Final] Готові до моделювання: {len(df_final)} країн.")

# --- ВИВІД СПИСКУ СУСІДІВ ---
print("\n" + "-" * 40)
print("🗺️  ФІНАЛЬНА КАРТА СУСІДІВ (W)")
print("-" * 40)
for country in w.id_order:
    neighbors = w.neighbors[country]
    print(f"{country:<15} -> {neighbors}")
print("-" * 40)

# ==========================================
# 4. РОЗРАХУНОК ЗМІННИХ + ЦЕНТРУВАННЯ
# ==========================================
df_final['Growth'] = (np.log(df_final[col_end]) - np.log(df_final[col_start])) / (end_year - start_year)
df_final['ln_Initial'] = np.log(df_final[col_start])

# ЦЕНТРУВАННЯ (Як в OLS - це може допомогти стабілізувати результати)
df_final['ln_Initial_c'] = df_final['ln_Initial'] - df_final['ln_Initial'].mean()

# ==========================================
# 5. ЗАПУСК SAR МОДЕЛЕЙ (З БАЗОВОЮ МОДЕЛЛЮ)
# ==========================================
results = []
y = df_final['Growth'].values.reshape(-1, 1)

print("\n[Modeling] Запуск моделей Spatial Autoregression...")

# --- 1. БАЗОВА МОДЕЛЬ (Тільки ВВП + Сусіди) ---
try:
    x_base = df_final[['ln_Initial_c']].values  # Тільки ВВП
    name_x_base = ['ln_Initial_c']

    model_base = ML_Lag(y, x_base, w=w, name_y='Growth', name_x=name_x_base)

    rho_val = model_base.rho
    rho_p = model_base.z_stat[2][1]  # Індекс 2, бо змінні: Const, GDP. Далі Rho.

    results.append({
        'Model': 'Base SAR (Econ Only)',
        'Rho (Spillover)': rho_val,
        'Rho P-val': rho_p,
        'Factor Coef': np.nan,  # Фактора немає
        'Factor P-val': np.nan,
        'AIC': model_base.aic
    })
    print(f"   ✅ Base SAR model calculated (AIC: {model_base.aic:.2f})")
except Exception as e:
    print(f"   ❌ Помилка Base SAR: {e}")

# --- 2. ФАКТОРНІ МОДЕЛІ ---
for fac in factors_to_test:
    if fac not in df_final.columns:
        continue

    # X = [Initial GDP, Factor]
    x = df_final[['ln_Initial_c', fac]].values
    name_x = ['ln_Initial_c', fac]

    try:
        model = ML_Lag(y, x, w=w, name_y='Growth', name_x=name_x)

        # Індекси: 0=Const, 1=GDP, 2=Factor, 3=Rho
        rho_val = model.rho
        rho_p = model.z_stat[3][1]

        factor_coef = model.betas[2][0]
        factor_p = model.z_stat[2][1]

        results.append({
            'Model': f'SAR + {fac}',
            'Rho (Spillover)': rho_val,
            'Rho P-val': rho_p,
            'Factor Coef': factor_coef,
            'Factor P-val': factor_p,
            'AIC': model.aic
        })
    except Exception as e:
        print(f"   ❌ Помилка {fac}: {e}")

# ==========================================
# 6. ВИВІД РЕЗУЛЬТАТІВ ТА ЗВІТУ
# ==========================================
if results:
    res_df = pd.DataFrame(results).sort_values('AIC')

    print("\n" + "-" * 90)
    print("🏆 РЕЗУЛЬТАТИ ПОРІВНЯННЯ ПРОСТОРОВИХ МОДЕЛЕЙ")
    print("-" * 90)
    print(res_df[['Model', 'Rho (Spillover)', 'Rho P-val', 'Factor Coef', 'Factor P-val', 'AIC']].round(4).to_string(
        index=False))

    best = res_df.iloc[0]
    best_factor_name = best['Model'].split('+ ')[1]

    print("\n" + "=" * 80)
    print(f"📄 ДЕТАЛЬНИЙ ЗВІТ ДЛЯ НАЙКРАЩОЇ МОДЕЛІ: {best['Model']}")
    print("=" * 80)

    x_best = df_final[['ln_Initial_c', best_factor_name]].values
    name_x_best = ['ln_Initial_c', best_factor_name]
    best_sar_model = ML_Lag(y, x_best, w=w, name_y='Growth', name_x=name_x_best)
    print(best_sar_model.summary)
else:
    print("⚠️ Немає результатів.")

# ==============================================================================
# 7. ГЕНЕРАЦІЯ ФІНАЛЬНИХ ІЛЮСТРАЦІЙ (SAR)
# ==============================================================================
if results:
    print("\n" + "=" * 80)
    print("📊 ГЕНЕРАЦІЯ ІЛЮСТРАЦІЙ")
    print("=" * 80)
    sns.set_theme(style="whitegrid")

    # Словник для перекладу назв країн українською
    eng_to_ukr = {
        'Austria': 'Австрія', 'Belgium': 'Бельгія', 'Bulgaria': 'Болгарія',
        'Croatia': 'Хорватія', 'Cyprus': 'Кіпр', 'Czechia': 'Чехія',
        'Denmark': 'Данія', 'Estonia': 'Естонія', 'Finland': 'Фінляндія',
        'France': 'Франція', 'Germany': 'Німеччина', 'Greece': 'Греція',
        'Hungary': 'Угорщина', 'Ireland': 'Ірландія', 'Italy': 'Італія',
        'Latvia': 'Латвія', 'Lithuania': 'Литва', 'Luxembourg': 'Люксембург',
        'Malta': 'Мальта', 'Netherlands': 'Нідерланди', 'Poland': 'Польща',
        'Portugal': 'Португалія', 'Romania': 'Румунія', 'Slovak Republic': 'Словаччина',
        'Slovenia': 'Словенія', 'Spain': 'Іспанія', 'Sweden': 'Швеція',
        'United Kingdom': 'Велика Британія', 'Ukraine': 'Україна'
    }

    # ---------------------------------------------------------
    # 📊 ІЛЮСТРАЦІЯ 1: Карта просторових зв'язків (Network Graph)
    # ---------------------------------------------------------
    plt.figure(figsize=(12, 10))  # Трохи збільшив розмір для зручності

    # Створюємо граф з матриці ваг PySAL
    G = nx.Graph()
    for i, country in enumerate(w.id_order):
        G.add_node(country)
        for neighbor, weight in w[country].items():
            if weight > 0:
                G.add_edge(country, neighbor)

    # Визначаємо позиції вузлів (алгоритм Kamada-Kawai дає гарну розкладку для Європи)
    pos = nx.kamada_kawai_layout(G)

    # Малюємо вузли
    nx.draw_networkx_nodes(G, pos, node_size=3500, node_color='#4C72B0', alpha=0.9)

    # Малюємо ребра (зв'язки)
    nx.draw_networkx_edges(G, pos, width=1.5, alpha=0.6, edge_color='gray')

    # Формуємо підписи українською
    labels = {}
    for node in G.nodes():
        # Якщо країни немає в словнику, залишаємо англійську назву
        labels[node] = eng_to_ukr.get(node, node)

    # Додаємо підписи (трохи жирніший шрифт для читабельності)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_color='white', font_weight='bold',
                            font_family='Arial')

    plt.title(f"Карта просторових зв'язків країн Європи\nКраїн у вибірці: {len(w.id_order)}",
              fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 📊 ІЛЮСТРАЦІЯ 2: Порівняльна таблиця AIC (Bar Chart)
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 5))

    # Сортуємо від меншого AIC (краще) до більшого
    res_df_sorted = res_df.sort_values('AIC', ascending=True)

    # Оскільки AIC від'ємний, менше число = краще.
    # Але на графіку візуально "вищий стовпчик" часто сприймається як кращий.
    # Тому ми просто відобразимо значення AIC як є.

    sns.barplot(x='AIC', y='Model', data=res_df_sorted, palette='viridis')

    plt.title('Якість моделей SAR (Критерій Акаіке)\nМенше значення = Краща модель', fontsize=14)
    plt.xlabel('Критерій Акаіке (AIC)', fontsize=12)
    plt.ylabel('Модель', fontsize=12)
    plt.axvline(x=res_df_sorted.iloc[0]['AIC'], color='red', linestyle='--', label='Найкраща модель')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 📊 ІЛЮСТРАЦІЯ 3: Діаграма ефектів (Impacts Analysis)
    # ---------------------------------------------------------
    # Розрахунок ефектів (Direct, Indirect, Total) для найкращої моделі
    # Використовуємо формули для просторового лага (LeSage & Pace)
    # Це спрощена апроксимація, оскільки spreg не завжди повертає об'єкт impacts зручно

    rho = best['Rho (Spillover)']
    beta = best['Factor Coef']

    # Матриця множника (I - rho*W)^-1
    # Для спрощення беремо апроксимацію: Multiplier = 1 / (1 - rho)
    # Це груба оцінка, але для ілюстрації суті підходить
    multiplier = 1 / (1 - rho)

    total_effect = beta * multiplier
    direct_effect = best_sar_model.betas[2][0]  # Це наша бета (Direct impact aprox)
    indirect_effect = total_effect - direct_effect

    impacts_data = pd.DataFrame({
        'Effect Type': ['Прямий (Власний)', 'Опосередкований (Сусід)', 'Загальний'],
        'Value': [direct_effect, indirect_effect, total_effect]
    })

    plt.figure(figsize=(8, 6))

    # Стовпчикова діаграма з різними кольорами
    colors = ['#2ca02c', '#ff7f0e', '#1f77b4']  # Green, Orange, Blue
    bars = plt.bar(impacts_data['Effect Type'], impacts_data['Value'], color=colors, alpha=0.8)

    # Додаємо значення над стовпчиками
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.title(f"Розподіл впливу фактора {best_factor_name}\nRho = {rho:.3f}", fontsize=14)
    plt.ylabel('Величина ефекту (коефіцієнт)', fontsize=12)
    plt.axhline(0, color='black', linewidth=0.8)
    plt.tight_layout()
    plt.show()