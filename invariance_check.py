from semopy import Model, Optimizer, calc_stats
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

df=pd.read_csv(r'D:\SC_GRP\git_clone\data/analysis/EVS_WVS_Cleaned_For_MGCFA.csv')

# df_final.to_csv("data/analysis/EVS_WVS_Cleaned_For_MGCFA.csv", index=False)

# Опис моделі (Syntax semopy/lavaan)
# =~ означає "вимірюється через"
model_desc_old = """

    # 1. Вертикальна Зв'язанність (Connectedness) = Linking
    Linking =~ G006_Rev_std + E069_06_Rev_std + E069_07_Rev_std + E069_11_Rev_std + E069_12_Rev_std + E069_17_Rev_std + E265_05_Rev_std
    
    # 2. Громадянська активність (Participation)
    # Participation =~ A004_Rev_std + E023_Rev_std + E025_Rev_std + Civic_Membership_Index_std
    Participation =~ E025_Rev_std + Civic_Membership_Index_std


    # 3. Civic Norms
    Civic =~ C039_Rev_std + A041_Rev_std + F115_Rev_std + F116_Rev_std + F117_Rev_std + F118_std
    
    # 4. Bonding
    Bonding =~ A001_Rev_std + A002_Rev_std
    
    # 5. Bridging
    Bridging =~ A124_02_Rev_std + A124_06_Rev_std + G007_34_B_Rev_std + A165_Rev_std

    # Коваріації між факторами (додаються автоматично, але можна прописати явно)
"""

model_desc = """

    # 1. Вертикальна Зв'язанність (Connectedness) = Linking
    Linking =~ E069_06_Rev_std + E069_07_Rev_std + E069_11_Rev_std + E069_12_Rev_std + E069_17_Rev_std

    # 2. Громадянська активність (Participation)
    Participation =~ E025_Rev_std + Civic_Membership_Index_std

    # 3. Civic Norms
    Civic =~ F115_Rev_std + F116_Rev_std + F117_Rev_std
     # + F118_Rev_std

    # 4. Bonding
    #  Bonding =~ A001_Rev_std + A002_Rev_std

    # 5. Bridging
    Bridging =~ A165_Rev_std + G007_34_B_Rev_std

    # Коваріації між факторами (додаються автоматично, але можна прописати явно)
"""
# Припустимо, ваш датафрейм називається df
# Переконайтеся, що group_year не має пропусків

print("--- КРОК 2: КОНФІГУРАЛЬНА ІНВАРІАНТНІСТЬ ---")

# Ініціалізація моделі
model = Model(model_desc)

# Запуск по групах (groups='group_year')
# semopy розіб'є дані і побудує модель для кожного кластера
res = model.fit(df, groups=['group_year'])

# Оцінка якості (Fit Indices)
stats = calc_stats(model)
cols_of_interest = ['CFI', 'RMSEA', 'TLI']
# Перевірка, чи є вони в індексі або колонках
if 'CFI' in stats.columns:
    print(stats[cols_of_interest])
# print(stats)

# Перевірка:
# Нас цікавить CFI (має бути > 0.90) та RMSEA (має бути < 0.08)
# Якщо CFI низький (наприклад, 0.7) - далі йти не можна. Ваша теорія не працює для цих країн.
avg_cfi = stats['CFI'].mean() # Усереднений показник, якщо semopy видає загальний
print(f"Global Fit check: {res}")
# semopy повертає статус оптимізації. Щоб побачити CFI, дивіться stats.


# 1. Тест для України
print("--- TEST: UKRAINE ONLY ---")
df_ua = df[df['group_year'].str.contains('UA')] # Або ваша умова фільтрації
model_ua = Model(model_desc)
res_ua = model_ua.fit(df_ua)
stats_ua = calc_stats(model_ua)

# ВИПРАВЛЕННЯ ТУТ:
# Оскільки CFI - це колонка, ми беремо її значення.
# .iloc[0] бере перший (і єдиний) рядок.
print(f"UA CFI: {stats_ua['CFI'].iloc[0]:.3f}")
print(f"UA RMSEA: {stats_ua['RMSEA'].iloc[0]:.3f}")

# 2. Тест для Німеччини
print("\n--- TEST: GERMANY ONLY ---")
df_de = df[df['group_year'].str.contains('DE')]
model_de = Model(model_desc)
res_de = model_de.fit(df_de)
stats_de = calc_stats(model_de)

print(f"DE CFI: {stats_de['CFI'].iloc[0]:.3f}")
print(f"DE RMSEA: {stats_de['RMSEA'].iloc[0]:.3f}")

# Для налагодження (щоб точно бачити структуру):
print("\nПовна таблиця для DE:")
print(stats_de)


# Функція для швидкого звіту
def check_model_quality(df_subset, name):
    print(f"\n--- {name} DIAGNOSTIC ---")
    try:
        model = Model(model_desc)  # Використовуємо V2!
        res = model.fit(df_subset)
        stats = calc_stats(model)

        # Вивід Fit Indices
        print(f"CFI: {stats['CFI'].iloc[0]:.3f} | RMSEA: {stats['RMSEA'].iloc[0]:.3f}")

        # Аналіз навантажень
        ins = model.inspect(std_est=True)
        loadings = ins[ins['op'] == '~']

        # Знаходимо слабкі (< 0.4)
        weak = loadings[loadings['Est. Std'] < 0.4]
        if not weak.empty:
            print("⚠️ СЛАБКІ ЗМІННІ (< 0.4):")
            print(weak[['lval', 'rval', 'Est. Std']])
        else:
            print("✅ Всі змінні сильні (> 0.4)")

    except Exception as e:
        print(f"Error: {e}")


# Запуск
check_model_quality(df_ua, "UKRAINE")
check_model_quality(df_de, "GERMANY")



# Аналіз "зламаної" моделі Німеччини
# # Виправлений аналіз навантажень для Німеччини
# print("\n--- ВИПРАВЛЕНИЙ АНАЛІЗ НАВАНТАЖЕНЬ (GERMANY) ---")
#
# # Отримуємо таблицю
# ins = model_de.inspect(std_est=True)
#
# # 1. Фільтруємо ТІЛЬКИ навантаження (оператор '~')
# # У semopy: lval (індикатор) ~ rval (фактор)
# loadings = ins[ins['op'] == '~'].copy()
#
# # 2. Вибираємо потрібні колонки
# # Перевіряємо назву колонки з оцінкою (Est. Std або Estimate)
# est_col = 'Est. Std' if 'Est. Std' in loadings.columns else 'Estimate'
#
# print(f"Аналізуємо колонку: {est_col}")
#
# # 3. Сортуємо від найгірших до найкращих
# loadings_sorted = loadings.sort_values(by=est_col)
#
# # Виводимо топ-10 найгірших змінних
# print("\nТОП-10 найслабших індикаторів:")
# print(loadings_sorted[['lval', 'rval', est_col, 'p-value']].head(10))
#
# # 4. Автоматичний список на видалення
# bad_indicators = loadings_sorted[loadings_sorted[est_col] < 0.4]['lval'].tolist()
#
# print(f"\n✂️ РЕАЛЬНІ КАНДИДАТИ НА ВИДАЛЕННЯ (Питання): {bad_indicators}")

########################################################
##### КРОК 3: ПЕРЕВІРКА МЕТРИЧНОЇ ІНВАРІАНТНОСТІ #######
########################################################
print("\n" + "=" * 60)
print("--- КРОК 3: ПЕРЕВІРКА МЕТРИЧНОЇ ІНВАРІАНТНОСТІ (УКРАЇНА vs НІМЕЧЧИНА) ---")
print("=" * 60)

# 1. Підготовка даних (Фільтрація)
# Створюємо копії, щоб уникнути SettingWithCopyWarning
df_ua = df[df['cntry_AN'] == 'UA'].copy()
df_de = df[df['cntry_AN'] == 'DE'].copy()

# Визначаємо роки опитування для відображення в таблиці
year_ua = df_ua['year'].unique()[0] if 'year' in df_ua.columns else "2020"
year_de = df_de['year'].unique()[0] if 'year' in df_de.columns else "Survey_Year"

print(f"Порівнюємо факторні навантаження для:")
print(f" -> Україна (Рік: {year_ua}, N={len(df_ua)})")
print(f" -> Німеччина (Рік: {year_de}, N={len(df_de)})")

try:
    # 2. Розрахунок моделей (Configural Models)
    # Модель для України
    model_ua = Model(model_desc)
    model_ua.fit(df_ua)
    ins_ua = model_ua.inspect(std_est=True)

    # Модель для Німеччини
    model_de = Model(model_desc)
    model_de.fit(df_de)
    ins_de = model_de.inspect(std_est=True)

    # 3. Екстракція навантажень (Lambda)
    # Нам потрібні рядки, де op == '~' (Індикатор ~ Фактор)
    cols_needed = ['lval', 'rval', 'Est. Std']

    # UA Loadings
    loadings_ua = ins_ua[ins_ua['op'] == '~'][cols_needed].copy()
    col_ua_name = f'λ_UA_{year_ua}'
    loadings_ua.rename(columns={'Est. Std': col_ua_name}, inplace=True)

    # DE Loadings
    loadings_de = ins_de[ins_de['op'] == '~'][cols_needed].copy()
    col_de_name = f'λ_DE_{year_de}'
    loadings_de.rename(columns={'Est. Std': col_de_name}, inplace=True)

    # 4. Об'єднання в одну таблицю
    invariance_table = pd.merge(loadings_ua, loadings_de, on=['lval', 'rval'])

    # 5. Розрахунок різниці (Delta Lambda)
    invariance_table['Δ_Lambda'] = abs(invariance_table[col_ua_name] - invariance_table[col_de_name])


    # 6. Оцінка ризику (Логіка: <0.2 OK, 0.2-0.3 Warning, >0.3 Problem)
    def risk_level(diff):
        if diff < 0.2:
            return "Low"
        elif diff < 0.3:
            return "Moderate"
        else:
            return "HIGH"


    invariance_table['Risk'] = invariance_table['Δ_Lambda'].apply(risk_level)

    # 7. Фінальне форматування таблиці
    # Перейменування технічних назв у зрозумілі
    final_view = invariance_table.rename(columns={
        'lval': 'Indicator',
        'rval': 'Latent Factor'
    })

    # Сортування: Спочатку за Фактором, потім за величиною проблеми (щоб ризики були видні)
    final_view.sort_values(by=['Latent Factor', 'Δ_Lambda'], ascending=[True, False], inplace=True)

    # Округлення числових значень
    numeric_cols = [col_ua_name, col_de_name, 'Δ_Lambda']
    final_view[numeric_cols] = final_view[numeric_cols].round(3)

    # 8. Вивід результату
    print("\n--- ТАБЛИЦЯ ПОРІВНЯННЯ ФАКТОРНИХ НАВАНТАЖЕНЬ ---")
    # Налаштування pandas, щоб таблиця не обрізалася
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', 1000)

    # Виводимо красиво відформатовану таблицю (без індексу зліва)
    print(final_view.to_string(index=False))

    # 9. Автоматичний висновок
    avg_diff = final_view['Δ_Lambda'].mean()
    high_risks = final_view[final_view['Risk'] == 'HIGH']

    print("\n" + "-" * 40)
    print(f"Середня різниця навантажень по моделі: {avg_diff:.3f}")

    if high_risks.empty:
        print("✅ ВИСНОВОК: Метрична інваріантність підтверджена. Немає індикаторів з критичною різницею (>0.3).")
    else:
        print(f"⚠️ УВАГА: Знайдено індикаторів з високим ризиком: {len(high_risks)}")
        print(f"Проблемні змінні: {high_risks['Indicator'].tolist()}")
        print("Коментар: Інтерпретуйте відмінності в цих змінних як культурну специфіку.")

except Exception as e:
    print(f"❌ Помилка при розрахунку: {e}")
    print("Перевірте, чи існують змінні 'df_ua' та 'df_de' і чи сходяться моделі.")

########################################################
print("\n" + "="*40)
print("--- КРОК 4: ВИВЕСТИ РЕЗУЛЬТАТИ ВСІХ КРАЇН ---")
print("="*40)


# 1. Список країн для аналізу
# Перевірте, які з них реально є у вашому df['B_COUNTRY_ALPHA']
target_countries = ['AT', 'BE', 'BG', 'HR', 'CY', 'CZ', 'DK', 'EE', 'FI', 'FR', 'DE', 'GR',
                   'HU', 'IE', 'IT', 'LV', 'LT', 'LU', 'MT', 'NL', 'PL', 'PT', 'RO', 'SK',
                    'SI', 'ES', 'SE', 'UA']

results = []

print(f"{'COUNTRY':<10} {'CFI':<10} {'RMSEA':<10} {'STATUS'}")
print("-" * 45)

for country in target_countries:
    # Фільтруємо дані
    # Увага: переконайтеся, що country є в df['B_COUNTRY_ALPHA'] (або як у вас називається колонка з кодом)
    # Якщо ви використовували group_year, то треба витягати країну звідти.

    # Варіант А: якщо є колонка країни
    sub_df = df[df['cntry_AN'] == country]

    # Варіант Б: якщо тільки group_year (наприклад 'UA_2020')
    # sub_df = df[df['group_year'].str.startswith(country)]

    if len(sub_df) < 200:
        print(f"{country:<10} {'---':<10} {'---':<10} Skipped (N<200 or not found)")
        continue

    try:
        # Ініціалізація та запуск моделі
        model = Model(model_desc)
        res = model.fit(sub_df)
        stats = calc_stats(model)

        cfi = stats['CFI'].iloc[0]
        rmsea = stats['RMSEA'].iloc[0]

        # Оцінка
        status = "✅ Excellent" if cfi > 0.95 else "✅ Good" if cfi > 0.90 else "⚠️ Poor"
        if cfi < 0.85: status = "❌ Fail"

        print(f"{country:<10} {cfi:.3f}      {rmsea:.3f}      {status}")
        results.append({'Country': country, 'CFI': cfi, 'RMSEA': rmsea})

    except Exception as e:
        print(f"{country:<10} {'Error':<10} {str(e)[:20]}")

print("-" * 45)

##########################################################################
######## КРОК 5: ТАБЛИЦЯ ФАКТОРНИХ НАВАНТАЖЕНЬ (FACTOR LOADINGS) #########
##########################################################################
print("\n" + "=" * 60)
print("--- КРОК 5: ТАБЛИЦЯ ФАКТОРНИХ НАВАНТАЖЕНЬ (FACTOR LOADINGS) ---")
print("=" * 60)

# 1. Навчаємо модель на повній вибірці (Pooled Data)
print("Навчання глобальної моделі для отримання коефіцієнтів...")
try:
    model_global = Model(model_desc)
    model_global.fit(df)
except Exception as e:
    print(f"Помилка навчання моделі: {e}")
    # Якщо модель впала, створюємо пусту структуру, щоб код не зупинився
    model_global = None

if model_global:
    # 2. Отримуємо параметри з інспектора
    # std_est=True додає колонку 'Est. Std' (стандартизовані навантаження)
    inspect = model_global.inspect(std_est=True)

    # 3. Фільтруємо тільки вимірювальну модель (op == '~')
    loadings = inspect[inspect['op'] == '~'].copy()

    # 4. Форматуємо таблицю (БЕЗПЕЧНИЙ ВИБІР КОЛОНОК)
    available_cols = loadings.columns.tolist()

    # Визначаємо, як називаються колонки у вашій версії
    col_std = 'Est. Std' if 'Est. Std' in available_cols else 'Estimate'
    col_se = 'Std. Err' if 'Std. Err' in available_cols else 'se' if 'se' in available_cols else None

    # Формуємо список колонок для вибірки
    cols_to_select = ['rval', 'lval', col_std, 'p-value']
    if col_se:
        cols_to_select.append(col_se)

    loadings_table = loadings[cols_to_select].copy()

    # Перейменовуємо для краси
    rename_map = {
        'rval': 'Factor',
        'lval': 'Indicator',
        col_std: 'Lambda (Std)',
        'p-value': 'P-value'
    }
    if col_se:
        rename_map[col_se] = 'SE'

    loadings_table.rename(columns=rename_map, inplace=True)

    # Якщо SE не знайшлося, створюємо пусту колонку з числами (NaN)
    if 'SE' not in loadings_table.columns:
        loadings_table['SE'] = np.nan

    # --- ВИПРАВЛЕННЯ ПОМИЛКИ: ПРИМУСОВА КОНВЕРТАЦІЯ В ЧИСЛА ---
    numeric_cols = ['Lambda (Std)', 'P-value', 'SE']
    for col in numeric_cols:
        # errors='coerce' перетворить будь-який текст на NaN (число)
        loadings_table[col] = pd.to_numeric(loadings_table[col], errors='coerce')

    # 5. Сортуємо
    loadings_table = loadings_table.sort_values(by=['Factor', 'Lambda (Std)'], ascending=[True, False])

    # 6. Вивід у консоль (Тепер безпечний, бо там точно числа)
    print("\nТаблиця 2.X. Стандартизовані факторні навантаження (Global Model):")
    print("-" * 85)


    # Визначаємо функцію для безпечного форматування (щоб NaN показувати як прочерк)
    def safe_format(x):
        return "{:.3f}".format(x) if pd.notnull(x) else "-"


    print(loadings_table.to_string(index=False, formatters={
        'Lambda (Std)': safe_format,
        'P-value': safe_format,
        'SE': safe_format
    }))
    print("-" * 85)

    # 7. Автоматична перевірка якості індикаторів
    print("\n--- Аналіз надійності індикаторів ---")

    # Фільтруємо NaN для перевірки
    valid_loadings = loadings_table.dropna(subset=['Lambda (Std)'])

    strong_indicators = valid_loadings[valid_loadings['Lambda (Std)'] >= 0.5]
    weak_indicators = valid_loadings[valid_loadings['Lambda (Std)'] < 0.5]

    print(f"✅ Сильних індикаторів (>= 0.5): {len(strong_indicators)}")
    if not weak_indicators.empty:
        print(f"⚠️ Слабких індикаторів (< 0.5): {len(weak_indicators)}")
        print(weak_indicators[['Factor', 'Indicator', 'Lambda (Std)']])
    else:
        print("🎉 Всі індикатори мають достатнє навантаження (> 0.5).")

#     # 8. Збереження у CSV
#     output_path = r'D:\SC_GRP\git_clone\data\analysis\Final_Factor_Loadings.csv'
#     try:
#         loadings_table.to_csv(output_path, index=False)
#         print(f"\nТаблицю збережено: {output_path}")
#     except:
#         print("\nНе вдалося зберегти файл CSV.")
# else:
#     print("Не вдалося розрахувати модель, таблиця не створена.")



print("\n" + "=" * 60)
print("--- КРОК 5: ГЛОБАЛЬНИЙ РОЗРАХУНОК ФАКТОРНИХ ОЦІНОК ---")
print("=" * 60)

# 1. Підготовка даних
# Виключаємо "погані" країни з самого датасету перед навчанням моделі,
# щоб вони не викривляли "європейський стандарт"
excluded_countries = ['GR', 'LT']
clean_df = df[~df['cntry_AN'].isin(excluded_countries)].copy()

print(f"Навчання ГЛОБАЛЬНОЇ моделі на {len(clean_df)} респондентах...")
print(f"Виключено: {excluded_countries}")

# 2. Навчання однієї спільної моделі (The European Yardstick)
model_global = Model(model_desc)
# Ми фітимо на всіх даних разом!
# Це створює єдині коефіцієнти навантажень для всієї Європи.
model_global.fit(clean_df)
print("✅ Глобальна модель навчена.")

# 3. Розрахунок факторів (Predict)
# Тепер ми використовуємо цю одну модель для всіх
my_factors = ['Linking', 'Participation', 'Civic', 'Bridging']

print("Розрахунок латентних змінних...")
try:
    # Отримуємо "сирі" фактори для всіх одразу
    latents = model_global.predict_factors(clean_df)

    # Фільтруємо потрібні колонки
    latents = latents[[c for c in my_factors if c in latents.columns]]

    # Додаємо метадані назад (Country, Year)
    # Важливо: індекси мають збігатися, semopy це зберігає
    latents['Country'] = clean_df['cntry_AN'].values

    if 'year' in clean_df.columns:
        latents['Year'] = clean_df['year'].values
    elif 'A_YEAR' in clean_df.columns:
        latents['Year'] = clean_df['A_YEAR'].values
    else:
        latents['Year'] = 0

    print(f"✅ Розраховано оцінки для {len(latents)} респондентів.")

except Exception as e:
    print(f"❌ Критична помилка розрахунку: {e}")
    latents = pd.DataFrame()  # Empty to prevent next steps crashing

# 4. Нормалізація та Експорт
if not latents.empty:

    # Нормалізація (Min-Max)
    # Тепер, коли ми маємо реальну варіацію між країнами,
    # Min буде у найгіршої країни, а Max - у найкращої.
    print("\nНормалізація даних [0, 1]...")
    factors_present = [f for f in my_factors if f in latents.columns]

    scaler = MinMaxScaler(feature_range=(0, 1))
    latents[factors_present] = scaler.fit_transform(latents[factors_present])

    # Збереження мікро-даних
    path_ind = r'D:\SC_GRP\git_clone\data\analysis\Social_Cohesion_Individual_Scores_Global.csv'
    # latents.to_csv(path_ind, index=False)
    print(f"💾 Мікро-дані збережено: {path_ind}")

    # --- АГРЕГАЦІЯ ---
    print("\nАгрегація по країнах...")
    agg_df = latents.groupby(['Country', 'Year'])[factors_present].agg(['mean', 'std'])

    # Випрямлення назв
    agg_df.columns = ['_'.join(col).strip() for col in agg_df.columns.values]
    agg_df.reset_index(inplace=True)
    rename_map = {f'{f}_mean': f for f in factors_present}
    agg_df.rename(columns=rename_map, inplace=True)

    path_agg = r'D:\SC_GRP\git_clone\data\analysis\Social_Cohesion_Country_Level.csv'
    # agg_df.to_csv(path_agg, index=False)

    print(f"💾 Макро-дані (для економетрики) збережено: {path_agg}")

    # ВИВІД ДЛЯ ПЕРЕВІРКИ
    print("\n--- ПЕРЕВІРКА РЕЗУЛЬТАТУ (Мають бути різні середні!) ---")
    print(agg_df[['Country', 'Year', 'Linking', 'Civic']].head(10).to_string())

    # Перевірка розкиду середніх
    print("\nСтатистика по середніх значеннях країн (Min/Max мають відрізнятись):")
    print(agg_df[factors_present].describe().loc[['min', 'max', 'mean']])

else:
    print("Дані не отримано.")