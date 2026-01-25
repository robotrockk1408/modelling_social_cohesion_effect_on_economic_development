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
            'SC_Connectedness': row.get('Connectedness'),
            'SC_Civic': row.get('Civic'),
            'SC_Bridging': row.get('Bridging'),
            'SC_Participation': row.get('Participation'),
            'SC_Connectedness_std': row.get('Connectedness_std'),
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

plt.figure(figsize=(10, 6))

# Передбачені значення
df_reg['Predicted_ln_Y'] = model_1.predict(df_reg)

sns.scatterplot(x='ln_Y', y='Predicted_ln_Y', data=df_reg, hue='Country', s=100)
# Лінія ідеального передбачення
plt.plot([df_reg['ln_Y'].min(), df_reg['ln_Y'].max()],
         [df_reg['ln_Y'].min(), df_reg['ln_Y'].max()],
         color='red', linestyle='--')

plt.title('Baseline Model: Actual vs Predicted GDP (Log scale)')
plt.xlabel('Actual ln(GDP)')
plt.ylabel('Predicted ln(GDP) by Capital & Labor')
plt.grid(True)
plt.show()

# 5. Аналіз залишків (Residuals)
# Це найцікавіше. Залишки - це та частина ВВП, яку НЕ пояснили гроші і робоча сила.
# Ваша гіпотеза: ці залишки корелюють зі згуртованістю.

df_reg['Residuals'] = model_1.resid

print("\n--- КОРЕЛЯЦІЯ ЗАЛИШКІВ ЗІ ЗГУРТОВАНІСТЮ ---")
print("Якщо кореляція значуща, значить згуртованість пояснює те, що не пояснила економіка.")
correlations = df_reg[['Residuals', 'SC_Connectedness', 'SC_Civic', "SC_Bridging", "SC_Participation",
                       'SC_Connectedness_std', 'SC_Civic_std', "SC_Bridging_std", "SC_Participation_std"]].corr()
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

# --- МОДЕЛЬ 4: Connectedness & Polarization ---
# Перевіримо гіпотезу про те, що поляризація (std) шкодить
print("\n" + "-"*50)
print("MODEL 4: Polarization Check (K, L, H, Connectedness, Conn_STD)")
print("-" * 50)

model_4 = smf.ols(formula='ln_Y ~ ln_K + ln_L + ln_H + SC_Connectedness + SC_Connectedness_std', data=df_final).fit()
print(model_4.summary())

# --- ПОРІВНЯННЯ РЕЗУЛЬТАТІВ ---
print("\n" + "="*30)
print("   ПОРІВНЯННЯ ЕФЕКТИВНОСТІ   ")
print("="*30)
print(f"Baseline R2 (Economics only): {model_2.rsquared:.3f}")
print(f"Model 3 R2 (+ Participation): {model_3.rsquared:.3f}")
print(f"Model 4 R2 (+ Polarization):  {model_4.rsquared:.3f}")

delta = model_3.rsquared - model_2.rsquared
print(f"\n🔥 ПРИРІСТ ПОЯСНЮВАЛЬНОЇ СИЛИ: +{delta*100:.1f}%")
print("Це той відсоток ВВП, який створюється завдяки активності громадян!")

print("\n" + "=" * 60)
print("--- ЕТАП: ПОРІВНЯННЯ ВСІХ ФАКТОРІВ (HORSE RACE) ---")
print("=" * 60)

# 1. Завантаження даних
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')

    # Вибираємо рік для аналізу (наприклад, 2019, до ковіду)
    target_year = 2019

    # Формуємо робочий датасет
    cols = ['Country', f'GDP_PPP_{target_year}', f'Capital_Form_{target_year}', f'Labor_Part_{target_year}']

    # Список факторів для перевірки
    # Додаємо звичайні (Mean) і поляризацію (Std), якщо вони є
    factors_to_test = ['Participation', 'Connectedness', 'Civic', 'Bridging']

    # Перевіряємо, які колонки реально існують у файлі
    available_factors = [f for f in factors_to_test if f in df.columns]

    # Додаємо _std версії, якщо вони є (подивіться точні назви у вашому файлі, іноді це _std, іноді _SD)
    # Припустимо, що вони називаються 'Participation_std' тощо. Якщо ні - код просто пропустить.
    factors_std = [f"{f}_std" for f in factors_to_test]
    available_factors += [f for f in factors_std if f in df.columns]

    print(f"Будемо тестувати фактори: {available_factors}")

except FileNotFoundError:
    print("❌ Спочатку створіть Master_Dataset_Final.csv")
    exit()

# 2. Підготовка даних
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

        # Додаємо фактори
        for fac in available_factors:
            item[fac] = row[fac]

        reg_data.append(item)
    except:
        continue

df_race = pd.DataFrame(reg_data)
print(f"N = {len(df_race)}")

# 3. Цикл моделювання
results = []

# Спочатку Базова модель (без соціології)
base_mod = smf.ols('ln_Y ~ ln_K + ln_L', data=df_race).fit()
base_r2 = base_mod.rsquared_adj
print(f"Base Model Adj. R2: {base_r2:.3f}")

for fac in available_factors:
    # Формула: Y ~ K + L + Factor
    formula = f'ln_Y ~ ln_K + ln_L + {fac}'

    try:
        model = smf.ols(formula, data=df_race).fit()

        # Збираємо метрики
        r2_adj = model.rsquared_adj
        coef = model.params[fac]
        p_val = model.pvalues[fac]

        # Приріст якості
        delta_r2 = r2_adj - base_r2

        results.append({
            'Factor': fac,
            'Coef': coef,
            'P-value': p_val,
            'Adj_R2': r2_adj,
            'Delta_R2': delta_r2,
            'Significant': '✅' if p_val < 0.05 else ('⚠️' if p_val < 0.1 else '❌')
        })
    except Exception as e:
        print(f"Error modeling {fac}: {e}")

# 4. Вивід результатів
results_df = pd.DataFrame(results).sort_values(by='Adj_R2', ascending=False)

print("\n" + "=" * 60)
print("🏆 РЕЗУЛЬТАТИ ЗМАГАННЯ ФАКТОРІВ (HORSE RACE RESULTS) 🏆")
print("=" * 60)
print(results_df[['Factor', 'Significant', 'Coef', 'P-value', 'Adj_R2', 'Delta_R2']].to_string(index=False))

print("\n--- ВИСНОВКИ ---")
best_factor = results_df.iloc[0]
print(f"1. Найсильніший фактор: {best_factor['Factor']} (R2 = {best_factor['Adj_R2']:.3f})")
if results_df['Significant'].str.contains('✅').any():
    print("2. Є статистично значущі соціальні драйвери.")
else:
    print("2. Жоден фактор не показав високої значущості окремо.")