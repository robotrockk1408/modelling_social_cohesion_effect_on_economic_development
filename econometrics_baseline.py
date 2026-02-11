import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "=" * 60)
print("--- ЕТАП 7: ПОБУДОВА БАЗОВИХ МОДЕЛЕЙ (BASELINE COBB-DOUGLAS) ---")
print("=" * 60)

# 1. Завантаження даних
try:
    path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
    df = pd.read_csv(path)
    print(f"✅ Дані завантажено: {df.shape}")
except FileNotFoundError:
    print("❌ Файл не знайдено. Спочатку виконайте Крок 6.")
    exit()

# 2. Підготовка даних для регресії
# Нам потрібно витягнути значення GDP, K, L, H саме для ТОГО року,
# коли проводилося опитування (зміння 'Year').

regression_data = []

print("Формування вибірки для регресії...")

for idx, row in df.iterrows():
    country = row['Country']
    year = int(row['Year'])

    # Формуємо назви колонок, які треба знайти
    col_gdp = f"GDP_PPP_{year}"
    col_cap = f"Capital_Form_{year}"
    col_lab = f"Labor_Part_{year}"
    col_edu = f"Edu_Exp_{year}"

    # Перевіряємо, чи існують такі колонки і чи є в них дані
    try:
        # Збираємо словник з даними
        record = {
            'Country': country,
            'Year': year,
            # Економічні змінні
            'Y': row[col_gdp],  # ВВП
            'K': row[col_cap],  # Капітал
            'L': row[col_lab],  # Праця
            'H': row[col_edu],  # Освіта (Human Capital)
            # Наші фактори згуртованості (знадобляться пізніше, беремо просто щоб були)
            'SC_Linking': row.get('Linking'),
            'SC_Civic': row.get('Civic'),
            'SC_Bridging': row.get('Bridging'),
            'SC_Participation': row.get('Participation'),
            'SC_Linking_std': row.get('Linking_std'),
            'SC_Civic_std': row.get('Civic_std'),
            'SC_Bridging_std': row.get('Bridging_std'),
            'SC_Participation_std': row.get('Participation_std'),

        }
        regression_data.append(record)
    except KeyError:
        print(f"⚠️ Пропущено {country}-{year}: відсутні економічні дані за цей рік у датасеті.")

# Створюємо чистий датафрейм для моделювання
df_reg = pd.DataFrame(regression_data)

# Видаляємо рядки з пустими значеннями (NaN)
print(f"Початкова кількість спостережень: {len(df_reg)}")
df_reg.dropna(subset=['Y', 'K', 'L'], inplace=True)  # H (освіта) іноді має пропуски, можна поки не видаляти
print(f"Після видалення пустих GDP/K/L: {len(df_reg)}")

# 3. Логарифмування (Log-Log Transformation)
# Кобб-Дуглас лінійний тільки в логарифмах
df_reg['ln_Y'] = np.log(df_reg['Y'])
df_reg['ln_K'] = np.log(df_reg['K'])
df_reg['ln_L'] = np.log(df_reg['L'])
# Для освіти додамо small value, якщо є нулі, але зазвичай там > 0
# Якщо education багато пропусків, зробимо окрему модель
df_reg['ln_H'] = np.log(df_reg['H'])

# --- МОДЕЛЬ 1: КЛАСИЧНА (Y ~ K + L) ---
print("\n" + "-" * 40)
print("MODEL 1: Classical Cobb-Douglas (K, L)")
print("-"*40)

# Формула: ln(Y) = b0 + b1*ln(K) + b2*ln(L)
model_1 = smf.ols(formula='ln_Y ~ ln_K + ln_L', data=df_reg).fit()

print(model_1.summary())

# --- МОДЕЛЬ 2: РОЗШИРЕНА (Y ~ K + L + H) ---
# Видаляємо пропуски для освіти тільки для цієї моделі
df_reg_edu = df_reg.dropna(subset=['ln_H'])

print("\n" + "-" * 40)
print(f"MODEL 2: Augmented Cobb-Douglas (K, L, H) [N={len(df_reg_edu)}]")
print("-" * 40)

model_2 = smf.ols(formula='ln_Y ~ ln_K + ln_L + ln_H', data=df_reg_edu).fit()

print(model_2.summary())

# 4. ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ (Actual vs Predicted)
# Ми хочемо побачити, наскільки добре економіка пояснюється ТІЛЬКИ капіталом і працею.
# Якщо точки лежать далеко від лінії, значить є "щось ще" (ваша згуртованість!)

plt.figure(figsize=(10, 8))

# Передбачені значення
df_reg['Predicted_ln_Y'] = model_1.predict(df_reg)

# hue=None, бо ми підпишемо текстом
sns.scatterplot(x='ln_Y', y='Predicted_ln_Y', data=df_reg, s=150, color='royalblue')

# Лінія
plt.plot([df_reg['ln_Y'].min(), df_reg['ln_Y'].max()],
         [df_reg['ln_Y'].min(), df_reg['ln_Y'].max()],
         color='red', linestyle='--')

# --- ПІДПИСИ ТОЧОК ---
# Проходимо по кожній точці і ставимо текст
for i in range(df_reg.shape[0]):
    plt.text(
        x=df_reg.ln_Y.iloc[i]+0.02, # Трохи зсуваємо вправо
        y=df_reg.Predicted_ln_Y.iloc[i],
        s=df_reg.Country.iloc[i],
        fontdict=dict(color='black', size=9),
        alpha=0.7
    )

plt.title('Baseline Model: Actual vs Predicted GDP')
plt.xlabel('Actual ln(GDP)')
plt.ylabel('Predicted ln(GDP)')
plt.grid(True)
plt.show()

# 5. Аналіз залишків (Residuals)
# Це найцікавіше. Залишки - це та частина ВВП, яку НЕ пояснили гроші і робоча сила.
# Ваша гіпотеза: ці залишки корелюють зі згуртованістю.

df_reg['Residuals'] = model_1.resid

print("\n--- КОРЕЛЯЦІЯ ЗАЛИШКІВ ЗІ ЗГУРТОВАНІСТЮ ---")
print("Якщо кореляція значуща, значить згуртованість пояснює те, що не пояснила економіка.")
correlations = df_reg[['Residuals', 'SC_Linking', 'SC_Civic', "SC_Bridging", "SC_Participation",
                       'SC_Linking_std', 'SC_Civic_std', "SC_Bridging_std", "SC_Participation_std"]].corr()
print(correlations['Residuals'])

print("\n" + "="*60)
print("--- ЕТАП 8: ФІНАЛЬНА МОДЕЛЬ (COBB-DOUGLAS + SOCIAL COHESION) ---")
print("="*60)

# Ми вже маємо df_reg з попереднього кроку.
# Додамо логарифм згуртованості (щоб зберегти еластичність log-log)
# Але оскільки фактори нормалізовані [0,1], log(0) дасть -inf.
# Тому додаємо +0.01 (small constant) або використовуємо лінійну форму для SC.
# В науці часто використовують лінійну форму для індексів (semi-log model).
# ln(Y) = ln(K) + ln(L) + SC

# Створимо копію для чистоти
df_final = df_reg.copy()

# --- МОДЕЛЬ 3: Participation Driven Economy ---
print("\n" + "-"*50)
print("MODEL 3: The 'Participation' Factor (K, L, H, Participation)")
print("-" * 50)

# Y ~ K + L + H + SC_Participation
model_3 = smf.ols(formula='ln_Y ~ ln_K + ln_L + ln_H + SC_Participation', data=df_final).fit()
print(model_3.summary())

# --- МОДЕЛЬ 4: Participation & Linking Driven Economy ---
print("\n" + "-"*50)
print("MODEL 4: Participation & Linking Factor (K, L, Participation, Linking)")
print("-" * 50)

# Y ~ K + L + H + SC_Participation
model_4 = smf.ols(formula='ln_Y ~ ln_K + ln_L + SC_Participation + SC_Linking', data=df_final).fit()
print(model_4.summary())

# --- МОДЕЛЬ 5: Linking & Polarization ---
# Перевіримо гіпотезу про те, що поляризація (std) шкодить
print("\n" + "-"*50)
print("MODEL 5: Polarization Check (K, L, H, Linking, Linking_std)")
print("-" * 50)

model_5 = smf.ols(formula='ln_Y ~ ln_K + ln_L + ln_H + SC_Linking + SC_Linking_std', data=df_final).fit()
print(model_5.summary())

# --- ПОРІВНЯННЯ РЕЗУЛЬТАТІВ ---
print("\n" + "="*30)
print("   ПОРІВНЯННЯ ЕФЕКТИВНОСТІ   ")
print("="*30)
print(f"Baseline R2 (Economics only): {model_1.rsquared:.3f}")
print(f"Model 3 R2 (+ Participation): {model_3.rsquared:.3f}")
print(f"Model 4 R2 (+ Participation & Linking): {model_3.rsquared:.3f}")
print(f"Model 5 R2 (+ Polarization):  {model_4.rsquared:.3f}")

delta = model_4.rsquared - model_1.rsquared
print(f"\n🔥 ПРИРІСТ ПОЯСНЮВАЛЬНОЇ СИЛИ: +{delta*100:.1f}%")
print("Це той відсоток ВВП, який створюється завдяки активності громадян і надійним інституціям!")

#################################################################
##  ЕТАП: ПОРІВНЯННЯ ВСІХ ФАКТОРІВ (HORSE RACE: SINGLE & DUAL) ##
#################################################################
print("\n" + "=" * 60)
print("--- ЕТАП: ПОРІВНЯННЯ ВСІХ ФАКТОРІВ (HORSE RACE: SINGLE & DUAL) ---")
print("=" * 60)

# 1. Завантаження даних
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')
    target_year = 2019
    print(f"Аналіз для року: {target_year}")

    # Перевірка наявності необхідних колонок
    base_vars = ['Participation', 'Linking', 'Bridging', 'Civic']
    # Генеруємо назви std версій
    std_vars = [f"{v}_std" for v in base_vars]

    # Створюємо список всіх потенційних факторів, які будемо шукати в CSV
    potential_factors = base_vars + std_vars

    # Фільтруємо ті, що реально є в датасеті
    available_factors = [f for f in potential_factors if f in df.columns]
    print(f"Доступні фактори для тесту: {available_factors}")

except FileNotFoundError:
    print("❌ Спочатку створіть Master_Dataset_Final.csv")
    exit()

# 2. Підготовка даних (GDP, K, L + Factors)
reg_data = []
for idx, row in df.iterrows():
    try:
        y_val = row[f'GDP_PPP_{target_year}']
        k_val = row[f'Capital_Form_{target_year}']
        l_val = row[f'Labor_Part_{target_year}']

        if pd.isna(y_val) or pd.isna(k_val) or pd.isna(l_val): continue

        item = {
            'ln_Y': np.log(y_val),
            'ln_K': np.log(k_val),
            'ln_L': np.log(l_val)
        }

        # Додаємо фактори (якщо значення не пусте)
        for fac in available_factors:
            if pd.notna(row[fac]):
                item[fac] = row[fac]
            else:
                item[fac] = np.nan

        reg_data.append(item)
    except:
        continue

df_race = pd.DataFrame(reg_data).dropna()  # Видаляємо рядки, де хоч чогось немає
print(f"Кількість спостережень (N) після очистки: {len(df_race)}")

# 3. Базова модель (Benchmark)
base_mod = smf.ols('ln_Y ~ ln_K + ln_L', data=df_race).fit()
base_r2 = base_mod.rsquared_adj
print(f"Base Model (K+L) Adj. R2: {base_r2:.3f}")

results = []

# --- ЧАСТИНА 1: ОДИНОЧНІ ФАКТОРИ (SINGLE FACTORS) ---
for fac in available_factors:
    formula = f'ln_Y ~ ln_K + ln_L + {fac}'
    try:
        model = smf.ols(formula, data=df_race).fit()

        # Записуємо результати
        pval = model.pvalues[fac]
        coef = model.params[fac]

        results.append({
            'Model Type': 'Single',
            'Variables': fac,
            'Adj_R2': model.rsquared_adj,
            'Delta_R2': model.rsquared_adj - base_r2,
            'Coef': f"{coef:.3f}",
            'P-value': f"{pval:.4f}",
            'Signif': '✅' if pval < 0.05 else '❌'
        })
    except Exception as e:
        print(f"Skip {fac}: {e}")

# --- ЧАСТИНА 2: КОМБІНОВАНІ МОДЕЛІ (DUAL FACTORS) ---
# Список пар, які ви просили
combinations = [
    ['Participation', 'Linking'],
    ['Participation', 'Bridging'],
    ['Participation', 'Linking_std']
]

for combo in combinations:
    # Перевіряємо, чи є обидві змінні в датасеті
    if not all(c in df_race.columns for c in combo):
        print(f"⚠️ Пропущено пару {combo}: відсутні дані.")
        continue

    # Формула: ln_Y ~ ln_K + ln_L + Var1 + Var2
    formula = f'ln_Y ~ ln_K + ln_L + {" + ".join(combo)}'

    try:
        model = smf.ols(formula, data=df_race).fit()

        # Форматуємо вивід для двох змінних
        # Coef: "2.5 / -4.1"
        coefs_str = " / ".join([f"{model.params[c]:.3f}" for c in combo])
        pvals_str = " / ".join([f"{model.pvalues[c]:.4f}" for c in combo])

        # Перевірка значущості: ✅✅ (обидві), ✅❌ (одна), ❌❌ (жодної)
        sigs = ["✅" if model.pvalues[c] < 0.05 else "❌" for c in combo]
        sig_str = " ".join(sigs)

        results.append({
            'Model Type': 'Dual',
            'Variables': " + ".join(combo),
            'Adj_R2': model.rsquared_adj,
            'Delta_R2': model.rsquared_adj - base_r2,
            'Coef': coefs_str,
            'P-value': pvals_str,
            'Signif': sig_str
        })
    except Exception as e:
        print(f"Error dual model {combo}: {e}")

# 4. Формування фінальної таблиці
results_df = pd.DataFrame(results).sort_values(by='Adj_R2', ascending=False)

# Красивий вивід
print("\n" + "=" * 80)
print("🏆 РЕЗУЛЬТАТИ ЗМАГАННЯ МОДЕЛЕЙ (HORSE RACE RESULTS) 🏆")
print("=" * 80)
# Налаштування pandas для повного відображення тексту
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', 1000)

print(results_df[['Variables', 'Adj_R2', 'Delta_R2', 'Signif', 'Coef', 'P-value']].to_string(index=False))

print("\n--- ЛЕГЕНДА ---")
print("Coef / P-value для парних моделей виводяться у порядку змінних у назві.")
print("Наприклад, для 'Part + Linking': перше число - це Part, друге - Linking.")

# Аналіз лідера
best_model = results_df.iloc[0]
print(f"\n🥇 НАЙКРАЩА МОДЕЛЬ: {best_model['Variables']}")
print(f"   R2 Adjusted: {best_model['Adj_R2']:.3f} (Приріст до бази: {best_model['Delta_R2'] * 100:.1f}%)")