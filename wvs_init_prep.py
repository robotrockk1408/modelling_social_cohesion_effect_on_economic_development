import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

### Крок 1. Фільтрація та обробка пропущених значень (Handling Missing Data)
# 1. Завантаження (тільки потрібні колонки)
# Q46-Q56 - це часто довіра, Q6-Q9 - сім'я тощо. Вставте свої коди.
cols_to_keep = (['cntry_AN', 'year', 'in_study', 'A001', 'A002',
                 'A041', 'A066', 'A067', 'A071', 'A072', 'A074', 'A079', 'A080_01', 'C039', 'E069_07',
                 'E069_11', 'E265_05', 'E265_06', 'F115', 'F116', 'F117', 'G007_34_B',
                 'A165', 'A124_02', 'A124_06',
                'F118', 'G006', 'E069_06', 'E069_12', 'E069_17',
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
print(df.shape)

# 5. Виведення таблиці кількості респондентів
print("\n--- Розподіл респондентів за країнами та роками ---")

# Створення зведеної таблиці (країни x роки)
# margins=True додасть рядок і стовпець "All" з підсумками
respondents_table = pd.crosstab(df['cntry_AN'], df['year'], margins=True, margins_name='Total')

# Вивід таблиці в консоль
print(respondents_table)

# # Опціонально: візуалізація за допомогою heatmap для швидкої оцінки наповненості
# plt.figure(figsize=(12, 8))
# sns.heatmap(respondents_table.iloc[:-1, :-1], annot=True, fmt='d', cmap='YlGnBu')
# plt.title('Кількість респондентів за країною та роком')
# plt.xlabel('Рік')
# plt.ylabel('Країна')
# plt.show()
#
### Крок 2. Рекодування шкал (Re-scaling & Reverse Coding)
# Формула: New_Value = (Max + Min) - Old_Value

# 'A002',
#                  'A041', 'A066', 'A067', 'A071', 'A072', 'A074', 'A079', 'A080_01', 'C039',
#                  'E265_05', 'E265_06', 'F115', 'F116', 'F117', 'G007_34_B',
#                  'A165', 'A124_02', 'A124_06',
#                 'F118', 'G006', 'E069_06', 'E069_07', 'E069_12', 'E069_17', 'E069_11',
#                 'A004', 'E023', 'E025'

#  F118 doesn't need reversing

df['F115_Rev'] = 11 - df['F115']
df['F116_Rev'] = 11 - df['F116']
df['F117_Rev'] = 11 - df['F117']
df['F118_Rev'] = 11 - df['F118']

df['C039_Rev'] = 6 - df['C039']

df['A001_Rev'] = 5 - df['A001']
df['A002_Rev'] = 5 - df['A002']
df['A004_Rev'] = 5 - df['A004']
df['E069_06_Rev'] = 5 - df['E069_06']
df['E069_17_Rev'] = 5 - df['E069_17']
df['E069_11_Rev'] = 5 - df['E069_11']
df['E069_12_Rev'] = 5 - df['E069_12']
df['E069_07_Rev'] = 5 - df['E069_07']
df['E023_Rev'] = 5 - df['E023']
df['G006_Rev'] = 5 - df['G006']
df['E265_05_Rev'] = 5 - df['E265_05']
df['E265_06_Rev'] = 5 - df['E265_06']
df['G007_34_B_Rev'] = 5 - df['G007_34_B']

df['E025_Rev'] = 4 - df['E025']

df['A124_02_Rev'] = 1 - df['A124_02']
df['A124_06_Rev'] = 1 - df['A124_06']

# 'A066', 'A067', 'A071', 'A072', 'A074', 'A079', 'A080_01'
df['A041_Rev'] = 1 - df['A041']
df['A066_Rev'] = 1 - df['A066']
df['A067_Rev'] = 1 - df['A067']
df['A071_Rev'] = 1 - df['A071']
df['A072_Rev'] = 1 - df['A072']
df['A074_Rev'] = 1 - df['A074']
df['A079_Rev'] = 1 - df['A079']
df['A080_01_Rev'] = 1 - df['A080_01']

df['A165_Rev'] = 3 - df['A165'] - 1

# Створюємо індекс активності (сума всіх членств)
membership_cols_rev = ['A066_Rev', 'A067_Rev', 'A071_Rev', 'A072_Rev', 'A074_Rev', 'A079_Rev', 'A080_01_Rev']
membership_cols = ['A066', 'A067', 'A071', 'A072', 'A074', 'A079', 'A080_01']
# Перед сумуванням переконайтесь, що там 0 і 1 (де 1 - це активність!)
# Якщо зараз 1 і 2, де 1 - активність, то замініть 2 на 0.

# Приклад створення індексу:
df['Civic_Membership_Index_Rev'] = df[membership_cols_rev].sum(axis=1)
df['Civic_Membership_Index'] = df[membership_cols].sum(axis=1)

### Check Skewness for every variable
# 1. Список змінних для перевірки
vars_to_check = [
    'A001_Rev', 'A002_Rev', 'A004_Rev', 'E069_06_Rev', 'E069_07_Rev',
    'E069_11_Rev', 'E069_12_Rev', 'E069_17_Rev', 'E023_Rev', 'C039_Rev',
    'G006_Rev', 'E025_Rev', 'E265_05_Rev', 'E265_06_Rev', 'A124_02_Rev', 'A124_06_Rev', 'G007_34_B_Rev', 'A041_Rev',
    'A066', 'A067', 'A071', 'A072', 'A074', 'A079', 'A080_01',
    'Civic_Membership_Index',
    'A165_Rev', 'F115_Rev', 'F116_Rev', 'F117_Rev', 'F118_Rev', 'F118'
]

# Перевіряємо, які змінні фактично існують у датафреймі, щоб код не впав з помилкою
existing_vars = [var for var in vars_to_check if var in df.columns]
missing_vars = [var for var in vars_to_check if var not in df.columns]

if missing_vars:
    print(f"УВАГА: Наступні змінні не знайдено в df: {missing_vars}")

# 2. Налаштування візуалізації
# Робимо сітку графіків (наприклад, по 3 в ряд)
n_cols = 3
n_rows = (len(existing_vars) + n_cols - 1) // n_cols

plt.figure(figsize=(15, 5 * n_rows))
plt.subplots_adjust(hspace=0.4, wspace=0.3)

problematic_vars = []

for i, var in enumerate(existing_vars):
    ax = plt.subplot(n_rows, n_cols, i + 1)

    # Розрахунок Skewness (ігноруючи NaN)
    skew_val = df[var].skew()

    # Побудова гістограми з лінією KDE (Kernel Density Estimate)
    sns.histplot(df[var].dropna(), kde=True, ax=ax, color='skyblue', edgecolor='black')

    # Оформлення графіка
    ax.set_title(f"{var}\nSkewness: {skew_val:.2f}", fontsize=10, fontweight='bold')
    ax.set_xlabel('Score')
    ax.set_ylabel('Frequency')

    # 3. Логіка перевірки "зламу моделі"
    # Якщо модуль skewness > 2 - це сильний перекіс
    if abs(skew_val) > 2:
        problematic_vars.append((var, skew_val))
        # Підсвічуємо фон червоним для наочності
        ax.set_facecolor('#fff0f0')
        ax.text(0.95, 0.95, 'HIGH SKEW!', transform=ax.transAxes,
                color='red', ha='right', va='top', fontweight='bold')

plt.show()

# 4. Підсумковий звіт
print("-" * 30)
print("РЕЗУЛЬТАТИ ПЕРЕВІРКИ РОЗПОДІЛУ")
print("-" * 30)
if problematic_vars:
    print("⚠️ ЗНАЙДЕНО ПРОБЛЕМНІ ЗМІННІ (Skewness > 2):")
    for var, skew in problematic_vars:
        print(f" -> {var}: {skew:.2f}")
    print("\nРекомендація: Розгляньте можливість виключення цих змінних або їх логарифмування.")
else:
    print("✅ Всі змінні мають допустимий рівень асиметрії (abs(skew) <= 2).")

### CREATING DESCRIPTIVE STATS TABLE
print("\n" + "="*60)
print("--- ГЕНЕРАЦІЯ ТАБЛИЦІ ОПИСОВИХ СТАТИСТИК ---")
print("="*60)

# Розраховуємо статистики для вибраних змінних
# describe() дає count, mean, std, min, max...
desc_stats = df[existing_vars].describe().T

# Додаємо Skewness та Kurtosis
desc_stats['Skewness'] = df[existing_vars].skew()
desc_stats['Kurtosis'] = df[existing_vars].kurtosis()

# Вибираємо та перейменовуємо потрібні колонки для Таблиці 2.2
final_table = desc_stats[['mean', 'std', 'Skewness', 'Kurtosis']].copy()
final_table.columns = ['Mean', 'SD', 'Skewness', 'Kurtosis']

# Округлюємо до 3 знаків після коми (стандарт APA)
final_table = final_table.round(3)

# Сортуємо за алфавітом або залишаємо як є (за бажанням)
# final_table.sort_index(inplace=True)

print(f"\nТаблиця 2.2. Описові статистики індикаторів (N = {len(df)})")
print("-" * 65)
print(final_table)
print("-" * 65)

# Збереження у CSV (щоб вставити у Word)
output_path = r'D:\SC_GRP\git_clone\data\analysis\Descriptive_Statistics_Table_2.2.csv'
try:
    final_table.to_csv(output_path)
    print(f"\nТаблицю збережено у файл: {output_path}")
except:
    print("\nНе вдалося зберегти CSV (перевірте шлях), але таблиця виведена вище.")

# Перевірка на сильну асиметрію (Skewness > |2|)
high_skew = final_table[abs(final_table['Skewness']) > 2]
if not high_skew.empty:
    print("\n⚠️ УВАГА! Змінні з високою асиметрією (> |2|):")
    print(high_skew[['Skewness', 'Kurtosis']])
else:
    print("\n✅ Критичної асиметрії не виявлено.")


### STANDARDIZATION OF VAR SCALES

# 1. Список змінних
vars_to_scale = [
    'A001_Rev', 'A002_Rev', 'A004_Rev', 'E069_06_Rev', 'E069_07_Rev',
    'E069_11_Rev', 'E069_12_Rev', 'E069_17_Rev', 'E023_Rev', 'C039_Rev',
    'G006_Rev', 'E025_Rev', 'E265_05_Rev', 'E265_06_Rev', 'A124_02_Rev', 'A124_06_Rev', 'G007_34_B_Rev',
    'A041_Rev', 'Civic_Membership_Index', 'Civic_Membership_Index_Rev',
    'A165_Rev', 'F115_Rev', 'F116_Rev', 'F117_Rev', 'F118_Rev', 'F118'
]

# Перевірка наявності змінних
existing_vars = [v for v in vars_to_scale if v in df.columns]
if len(existing_vars) != len(vars_to_scale):
    print(f"⚠️ Увага: Не знайдено змінні: {set(vars_to_scale) - set(existing_vars)}")

# 2. Налаштування шкал (ВАЖЛИВО: Перевірте по Codebook WVS)
# Тут ви маєте вказати теоретичний мінімум і максимум для кожного типу
scale_settings = {
    # Група 2-бальних шкал (наприклад, 0=min, 1=max)
    'scale_2': [
        'A124_02_Rev', 'A124_06_Rev', 'A165_Rev', 'A041_Rev'
    ],

    # Група 3-бальних шкал (наприклад, 1=min, 3=max)
    'scale_3': [
        'E025_Rev'
    ],

    # Група 4-бальних шкал (наприклад, 1=min, 4=max)
    'scale_4': [
        'A001_Rev', 'A002_Rev', 'A004_Rev', 'E069_06_Rev', 'E069_17_Rev', 'E069_11_Rev',
        'E069_12_Rev', 'E069_07_Rev', 'E023_Rev', 'G006_Rev',
        'E265_05_Rev', 'E265_06_Rev', 'G007_34_B_Rev'
    ],

    # Група 5-бальних шкал
    'scale_5': [
        'C039_Rev'
    ],

    # Група 7-бальних шкал
    'scale_7': [
        'Civic_Membership_Index', 'Civic_Membership_Index_Rev'
    ],

    # Група 10-бальних шкал
    'scale_10': [
        'F115_Rev', 'F116_Rev', 'F117_Rev', 'F118_Rev', 'F118'
    ]
}

# 3. Функція нормалізації
def min_max_scale(series, theo_min, theo_max):
    return (series - theo_min) / (theo_max - theo_min)


# 4. Процес стандартизації
# Створюємо нові колонки з суфіксом "_std" щоб не перезаписати оригінали
for var in existing_vars:
    new_col_name = var + '_std'

    # Визначаємо межі
    if var in scale_settings['scale_2']:
        t_min, t_max = 0, 1
    elif var in scale_settings['scale_3']:
        t_min, t_max = 1, 3
    elif var in scale_settings['scale_4']:
        t_min, t_max = 1, 4
    elif var in scale_settings['scale_5']:
        t_min, t_max = 1, 5
    elif var in scale_settings['scale_7']:
        t_min, t_max = 0, 7
    elif var in scale_settings['scale_10']:
        t_min, t_max = 1, 10
    else:
        # Fallback: Якщо змінна не описана в налаштуваннях - беремо з даних (не рекомендовано)
        t_min = df[var].min()
        t_max = df[var].max()
        print(f"ℹ️ Для {var} використано межі з даних: [{t_min}, {t_max}]")

    # Розрахунок
    df[new_col_name] = min_max_scale(df[var], t_min, t_max)

# 5. Перевірка результату
print("Стандартизація завершена. Приклад даних:")
cols_std = [v + '_std' for v in existing_vars]
print(df[cols_std].describe().loc[['min', 'max', 'mean']])

# Перевірка на вихід за межі (якщо в даних було сміття типу 5 у 4-бальній шкалі)
if (df[cols_std].max() > 1.00000001).any():
    print("\n⚠️ УВАГА: Деякі значення > 1. Перевірте очистку даних!")

### Крок 5. Створення групуючої змінної

# АБО, якщо важливий рік (якщо в одній країні було опитування в різні роки)
df['group_year'] = df['cntry_AN'] + '_' + df['year'].astype(str)

# Перевірте, чи достатньо людей в кожній групі
print(df['group_year'].value_counts())
# УВАГА: Якщо в групі менше 200 людей, MGCFA може не зійтися (non-convergence).

### CORRELATION MATRIX CHECK

# 1. Список ваших змінних (базові назви)
base_vars = [
    'A001_Rev', 'A002_Rev', 'A004_Rev', 'E069_06_Rev', 'E069_07_Rev',
    'E069_11_Rev', 'E069_12_Rev', 'E069_17_Rev', 'E023_Rev', 'C039_Rev',
    'G006_Rev', 'E025_Rev', 'E265_05_Rev', 'E265_06_Rev', 'A124_02_Rev', 'A124_06_Rev', 'G007_34_B_Rev',
    'A041_Rev', 'Civic_Membership_Index', 'Civic_Membership_Index_Rev',
    'A165_Rev', 'F115_Rev', 'F116_Rev', 'F117_Rev', 'F118_Rev', 'F118'
]

# Додаємо суфікс _std, оскільки ми працюємо зі стандартизованими даними
cols_std = [var + '_std' for var in base_vars]

# Перевірка наявності колонок у df
missing_cols = [c for c in cols_std if c not in df.columns]
if missing_cols:
    print(f"⚠️ ПОМИЛКА: Наступні колонки не знайдено в df: {missing_cols}")
    # Щоб код не впав, залишимо тільки ті, що є
    cols_std = [c for c in cols_std if c in df.columns]

# 2. Розрахунок кореляційної матриці
corr_matrix = df[cols_std].corr()

# 3. Візуалізація (Heatmap)
plt.figure(figsize=(14, 12))

# Створюємо маску, щоб приховати верхній трикутник (дублювання інформації)
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

# Малюємо теплову карту
heatmap = sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,  # Показувати цифри
    fmt=".2f",  # Формат цифр (2 знаки після коми)
    cmap='coolwarm',  # Кольорова гама (синій-червоний)
    vmin=-1, vmax=1,  # Межі легенди
    center=0,
    square=True,
    linewidths=.5,
    cbar_kws={"shrink": .5}
)

plt.title('Кореляційна матриця індикаторів згуртованості', fontsize=16)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# 4. Пошук та підсвітка змінних з кореляцією > 0.9 (Мультиколінеарність)
print("\n" + "=" * 50)
print("🔍 АНАЛІЗ МУЛЬТИКОЛІНЕАРНОСТІ (Threshold > 0.9)")
print("=" * 50)

high_corr_pairs = []

# Проходимо по матриці (тільки нижній трикутник, щоб не дублювати пари)
# Використовуємо .columns для індексації
for i in range(len(corr_matrix.columns)):
    for j in range(i):
        # Отримуємо значення кореляції
        val = corr_matrix.iloc[i, j]
        col_name_i = corr_matrix.columns[i]
        col_name_j = corr_matrix.columns[j]

        # Перевіряємо поріг (беремо модуль, бо -0.95 теж проблема)
        if abs(val) >= 0.90:
            high_corr_pairs.append((col_name_i, col_name_j, val))

if high_corr_pairs:
    print(f"⚠️ УВАГА! Знайдено {len(high_corr_pairs)} пар із критично високою кореляцією:")
    for v1, v2, r in high_corr_pairs:
        print(f"  🔴 {v1} <--> {v2} | r = {r:.3f}")
    print("\nРЕКОМЕНДАЦІЯ: Ці змінні дублюють одна одну.")
    print("Для MGCFA/SEM одну змінну з кожної пари потрібно ВИДАЛИТИ,")
    print("інакше модель не зійдеться (singular matrix error).")
else:
    print("✅ Критичної мультиколінеарності не виявлено. Всі r < 0.9.")

### NEW BLOCK: DOMAIN-SPECIFIC CORRELATION MATRICES

print("\n" + "=" * 60)
print("🔍 АНАЛІЗ КОРЕЛЯЦІЙ ЗА ТЕОРЕТИЧНИМИ ДОМЕНАМИ")
print("=" * 60)

# 1. Визначення доменів (Згідно вашої теоретичної моделі)
# Важливо: ми використовуємо назви змінних зі скрипта (з _std, якщо вони вже створені)
domains = {
    'Participation (Участь)': [
        'E025_Rev_std',
        'Civic_Membership_Index_std' # Використовуємо _std версію індексу
    ],
    'Bridging (Відкритість)': [
        'G007_34_B_Rev_std', 'A165_Rev_std'
    ],
    'Linking (Зв\'язаність/Довіра)': [
        'E069_06_Rev_std', 'E069_07_Rev_std',
        'E069_11_Rev_std', 'E069_12_Rev_std', 'E069_17_Rev_std'
    ],
    'Civic Norms (Громадянські норми)': [
        'F115_Rev_std', 'F116_Rev_std', 'F117_Rev_std'
    ],
    'Bonding (Близькі зв\'язки)': [
        'A001_Rev_std', 'A002_Rev_std'
    ]
}

# 2. Побудова графіків
# Перевіряємо, чи є змінні в датафреймі
for domain_name, vars_list in domains.items():
    # Фільтруємо ті, що реально існують у df
    valid_vars = [v for v in vars_list if v in df.columns]

    if len(valid_vars) < 2:
        print(f"⚠️ Пропуск домену '{domain_name}': менше 2 змінних знайдено.")
        continue

    # Розрахунок кореляції для блоку
    domain_corr = df[valid_vars].corr()

    # Візуалізація
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        domain_corr,
        annot=True,
        fmt=".2f",
        cmap='coolwarm',
        vmin=-1, vmax=1,
        square=True,
        linewidths=.5,
        cbar_kws={"shrink": .8}
    )
    plt.title(f'Кореляції: {domain_name}', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show() # Відображає графік одразу після генерації

    # Вивід середньої кореляції в блоці (Reliability proxy)
    # Беремо середнє з нижнього трикутника (без діагоналі)
    mask = np.tril(np.ones_like(domain_corr, dtype=bool), k=-1)
    mean_r = domain_corr.where(mask).stack().mean()
    print(f"📊 {domain_name}: Середня кореляція r = {mean_r:.3f}")

### SAVE THE RESULTS

df_final = df[['cntry_AN', 'year', 'group_year', 'A001_Rev_std', 'A002_Rev_std', 'A004_Rev_std', 'E069_06_Rev_std', 'E069_07_Rev_std',
    'E069_11_Rev_std', 'E069_12_Rev_std', 'E069_17_Rev_std', 'E023_Rev_std', 'C039_Rev_std',
    'G006_Rev_std', 'E025_Rev_std', 'E265_05_Rev_std', 'E265_06_Rev_std', 'A124_02_Rev_std', 'A124_06_Rev_std', 'G007_34_B_Rev_std',
    'A041_Rev_std', 'Civic_Membership_Index_std', 'Civic_Membership_Index_Rev_std',
    'A165_Rev_std', 'F115_Rev_std', 'F116_Rev_std', 'F117_Rev_std', 'F118_Rev_std', 'F118_std']]
df_final.to_csv("data/analysis/EVS_WVS_Cleaned_For_MGCFA.csv", index=False)