import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera
from scipy.stats import shapiro
import matplotlib.pyplot as plt
import seaborn as sns

# Налаштування відображення
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("\n" + "=" * 80)
print("🚀 ЗАПУСК КОМПЛЕКСНОГО РЕГРЕСІЙНОГО АНАЛІЗУ")
print("=" * 80)

# ---------------------------------------------------------
# 1. ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА ДАНИХ
# ---------------------------------------------------------
file_path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
base_year = 2019
stress_year = 2021  # Для прогностичного тесту

try:
    df = pd.read_csv(file_path)
    print(f"✅ Дані завантажено. Всього рядків: {len(df)}")
except FileNotFoundError:
    print("❌ Файл не знайдено.")
    exit()

# Словник для Dummy Post-Soviet (якщо немає в базі)
post_soviet_list = ['UA', 'PL', 'EE', 'LT', 'LV', 'CZ', 'SK', 'HU', 'RO', 'BG', 'HR', 'SI', 'MD', 'GE', 'BY', 'KZ']

reg_data = []

print(f"\n--- ПІДГОТОВКА ДАНИХ (BASE YEAR: {base_year}) ---")
for idx, row in df.iterrows():
    try:
        # Економіка 2019
        Y = row[f'GDP_PPP_{base_year}']
        K = row[f'Capital_Form_{base_year}']
        L = row[f'Labor_Part_{base_year}']
        H = row[f'Edu_Exp_{base_year}']

        # Економіка 2021 (для стрес-тесту)
        Y_2021 = row.get(f'GDP_PPP_{stress_year}', np.nan)

        # Соціальні фактори
        part = row['Participation']
        link = row['Linking']
        brid = row['Bridging']
        civ = row['Civic']
        part_std = row['Participation_std']
        link_std = row['Linking_std']
        brid_std = row['Bridging_std']
        civ_std = row['Civic_std']
        urb = row.get(f'Urban_Pop_{base_year}', 50)  # Якщо немає, ставимо середнє (заглушка)

        if any(pd.isna([Y, K, L, part])): continue
        if any(v <= 0 for v in [Y, K, L]): continue

        # Логарифмування
        item = {
            'Country': row['Country'],
            'ln_Y': np.log(Y),
            'ln_K': np.log(K),
            'ln_L': np.log(L),
            'ln_H': np.log(H) if pd.notna(H) and H > 0 else 0,
            # Соц фактори (лінійні)
            'SC_Part': part,
            'SC_Link': link,
            'SC_Brid': brid,
            'SC_Civic': civ,
            'SC_Part_std': part_std,
            'SC_Link_STD': link_std,
            'SC_Brid_std': brid_std,
            'SC_Civic_std': civ_std,
            # Контрольні
            'Urban_Rate': urb,
            'Post_Soviet': 1 if row['Country'] in post_soviet_list else 0,
            # Для стрес-тесту
            'ln_Y_2021': np.log(Y_2021) if pd.notna(Y_2021) and Y_2021 > 0 else np.nan
        }
        reg_data.append(item)
    except Exception as e:
        continue

df_reg = pd.DataFrame(reg_data)

# --- ЦЕНТРУВАННЯ (CENTERING) ---
# Це критичний етап для усунення мультиколінеарності
vars_to_center = ['ln_K', 'ln_L', 'ln_H']
for v in vars_to_center:
    df_reg[f'{v}_c'] = df_reg[v] - df_reg[v].mean()

print(f"Дані підготовлено та центровано. N = {len(df_reg)}")


# Допоміжна функція для VIF
def print_vif(X, name=""):
    vif_data = pd.DataFrame()
    vif_data["Variable"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    print(f"\n📊 VIF ({name}):")
    print(vif_data[vif_data['Variable'] != 'const'].round(2).to_string(index=False))


# Допоміжна функція для Pseudo-R2 (для RLM)
def get_pseudo_r2(y_true, y_pred):
    return np.corrcoef(y_true, y_pred)[0, 1] ** 2


# ---------------------------------------------------------
# ЕТАП I: ПОШУК "ЧИСТОЇ" БАЗИ
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("ЕТАП I: ВИБІР БАЗОВОЇ МОДЕЛІ (BASELINE SELECTION)")
print("=" * 60)

# Підготовка матриць
X_base = sm.add_constant(df_reg[['ln_K_c', 'ln_L_c']])
X_aug = sm.add_constant(df_reg[['ln_K_c', 'ln_L_c', 'ln_H_c']])
y = df_reg['ln_Y']

# 1. OLS (K+L)
model_ols_base = sm.OLS(y, X_base).fit()
print(model_ols_base.summary())
jb_test = jarque_bera(model_ols_base.resid)
print(f"\n1. OLS (K+L): R2={model_ols_base.rsquared_adj:.3f}, JB P-val={jb_test[1]:.4f}")
print_vif(X_base, "OLS K+L")

if jb_test[1] < 0.05:
    print("⚠️ УВАГА: Залишки розподілені ненормально! Рекомендується RLM.")

print("\n" + "-"*40)
print("🕵️‍♀️ ГЛИБОКА ДІАГНОСТИКА ЗАЛИШКІВ (OLS)")
print("-"*40)

residuals = model_ols_base.resid

# 1. Тест Жарка-Бера (вже є)
print(f"Jarque-Bera P-val: {jb_test[1]:.4f} ({'✅ Нормально' if jb_test[1]>0.05 else '❌ Проблема'})")

# 2. Тест Шапіро-Вілка (Золотий стандарт для N < 50)
shapiro_test = shapiro(residuals)
print(f"Shapiro-Wilk P-val: {shapiro_test.pvalue:.4f} ({'✅ Нормально' if shapiro_test.pvalue>0.05 else '❌ Проблема'})")

# # 3. Візуалізація (Q-Q Plot & Histogram)
# fig, ax = plt.subplots(1, 2, figsize=(12, 5))
#
# # Гістограма
# sns.histplot(residuals, kde=True, ax=ax[0], color='blue')
# ax[0].set_title('Histogram of Residuals')
# ax[0].set_xlabel('Residual Value')
#
# # Q-Q Plot
# sm.qqplot(residuals, line='45', fit=True, ax=ax[1])
# ax[1].set_title('Q-Q Plot (Normal Probability)')
#
# plt.tight_layout()
# plt.show()

# 2. OLS (K+L+H) - Перевірка Солоу
model_ols_aug = sm.OLS(y, X_aug).fit()
pval_h = model_ols_aug.pvalues['ln_H_c']
print(f"\n2. OLS (K+L+H): R2={model_ols_aug.rsquared_adj:.3f}, P-val(H)={pval_h:.4f}")

include_H = False
if pval_h < 0.1:
    print("✅ Освіта (H) значуща. Включаємо в базу.")
    include_H = True
else:
    print("❌ Освіта (H) незначуща. Відкидаємо.")

# 3. RLM (K+L) - Robust
rlm_base = sm.RLM(y, X_base, M=sm.robust.norms.HuberT()).fit()
pseudo_r2_rlm = get_pseudo_r2(y, rlm_base.fittedvalues)
print(f"\n3. RLM (K+L): Pseudo-R2={pseudo_r2_rlm:.3f}")

# Вибір фінальної бази
print("\n>>> РІШЕННЯ:")
if jb_test[1] < 0.05:
    print("Обрано RLM (K+L) через проблеми з нормальністю в OLS.")
    base_model = rlm_base
    base_vars = ['ln_K_c', 'ln_L_c']
else:
    print("Обрано OLS (K+L).")
    base_model = model_ols_base
    base_vars = ['ln_K_c', 'ln_L_c']

# # Візуалізація бази
# plt.figure(figsize=(8, 5))
# sns.scatterplot(x=y, y=base_model.fittedvalues, color='red', s=100)
# plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
# plt.title(f'Базова Модель: Емпіричний vs Прогнозований ВВП ( R2={base_model.rsquared_adj})')
# plt.xlabel('Емпіричний ВВП (Log)')
# plt.ylabel('Прогнозований ВВП (Log)')
# plt.grid(True)
# plt.show()

# Візуалізація бази (Графік 1)
plt.figure(figsize=(10, 6))

# Точки
sns.scatterplot(x=y, y=base_model.fittedvalues, color='red', s=100, label='Країни')

# Лінія ідеального прогнозу
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', label='Perfect Fit')

# Додавання підписів країн
# Використовуємо df_reg['Country'], переконуючись, що індекси співпадають з y
for i in range(len(df_reg)):
    try:
        # Трохи зміщуємо текст (y + 0.02), щоб він не перекривав точку
        plt.text(y.iloc[i], base_model.fittedvalues.iloc[i] + 0.02,
                 df_reg['Country'].iloc[i],
                 fontsize=9, ha='center', color='black')
    except:
        pass

# Заголовок з форматованим R2 (3 знаки)
r2_val = base_model.rsquared_adj if hasattr(base_model, 'rsquared_adj') else get_pseudo_r2(y, base_model.fittedvalues)
plt.title(f'Базова Модель: Емпіричний vs Прогнозований ВВП (Adj. R²={r2_val:.3f})')
plt.xlabel('Емпіричний ВВП (Log)')
plt.ylabel('Прогнозований ВВП (Log)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

# ---------------------------------------------------------
# ЕТАП II: АНАЛІЗ ЗАЛИШКІВ (RESIDUAL ANALYSIS)
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("ЕТАП II: АНАЛІЗ ЗАЛИШКІВ (SOCIAL LAG)")
print("=" * 60)

residuals = base_model.resid
social_cols = ['SC_Part', 'SC_Link', 'SC_Brid', 'SC_Civic', 'SC_Part_std', 'SC_Link_STD', 'SC_Brid_std', 'SC_Civic_std']

print("Кореляція помилок базової моделі з соціальними факторами:")
res_corr = df_reg[social_cols].apply(lambda x: x.corr(residuals))
print(res_corr.sort_values(ascending=False))

# Налаштування виводу для красивої таблиці
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.colheader_justify', 'center')  # Центрування заголовків

# ---------------------------------------------------------
# ЕТАП III: ТУРНІР ФАКТОРІВ (HORSE RACE) - OLS EXTENDED
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("🐎 ЕТАП III: ТУРНІР ФАКТОРІВ (HORSE RACE) - РОЗШИРЕНА ТАБЛИЦЯ")
print("=" * 100)

# Список моделей для тесту
models_to_test = [
    (['SC_Part'], 'Participation'),
    (['SC_Link'], 'Linking'),
    (['SC_Brid'], 'Bridging'),
    (['SC_Link_STD'], 'Polarization'),
    (['SC_Civic'], 'Civic'),
    (['SC_Part', 'SC_Link'], 'Part + Linking'),
    (['SC_Part', 'SC_Link_STD'], 'Part + Polarization'),  # Key Model
    (['SC_Part', 'SC_Brid'], 'Part + Bridging')
]

# Список для зберігання результатів
race_data = []

best_r2 = -999
best_model_res = None
best_model_name = ""
best_vars = []

for vars_list, name in models_to_test:
    # Формуємо X (Базові змінні + Тестові змінні)
    current_vars = base_vars + vars_list
    X_curr = sm.add_constant(df_reg[current_vars])

    # Будуємо OLS
    mod = sm.OLS(y, X_curr).fit()

    # Збираємо дані для кожного соціального фактора
    # Якщо факторів декілька (наприклад, Part + Link), записуємо їх через кому
    coef_str_list = []
    pval_str_list = []
    sig_check_list = []

    for v in vars_list:
        coef = mod.params[v]
        pval = mod.pvalues[v]

        # Форматуємо рядок: "2.54***" або "0.12"
        stars = ""
        if pval < 0.01:
            stars = "***"
        elif pval < 0.05:
            stars = "**"
        elif pval < 0.1:
            stars = "*"

        coef_str_list.append(f"{coef:.3f}{stars}")
        pval_str_list.append(f"{pval:.4f}")

        # Для колонки Sig. Vars (✅/❌)
        if pval < 0.05:
            sig_check_list.append(f"{v}✅")
        else:
            sig_check_list.append(f"{v}❌")

    # Об'єднуємо в один рядок (для мульти-факторних моделей)
    coef_display = " / ".join(coef_str_list)
    pval_display = " / ".join(pval_str_list)
    sig_display = ", ".join(sig_check_list)

    # Додаємо в список
    race_data.append({
        'Model': name,
        'Adj. R2': mod.rsquared_adj,
        'AIC': mod.aic,
        'Coef (Beta)': coef_display,
        'P-value': pval_display,
        'Verdict': sig_display
    })

    # Логіка вибору переможця
    if mod.rsquared_adj > best_r2:
        best_r2 = mod.rsquared_adj
        best_model_res = mod
        best_model_name = name
        best_vars = vars_list

# Створюємо DataFrame для красивого виводу
race_df = pd.DataFrame(race_data)

# Сортуємо за Adj. R2 (від кращого до гіршого)
race_df = race_df.sort_values(by='Adj. R2', ascending=False)

# Виводимо таблицю
print(race_df.to_string(index=False))

print("\n--- ЛЕГЕНДА ---")
print("*** p < 0.01 (Дуже сильний зв'язок)")
print("** p < 0.05 (Значущий зв'язок)")
print("* p < 0.10 (Слабкий зв'язок)")
print("Для моделей з двома факторами значення подаються через скісну риску (/).")

print(f"\n🏆 ПЕРЕМОЖЕЦЬ: {best_model_name} (Adj. R2 = {best_r2:.4f})")

print(best_model_res.summary())

print("\n" + "=" * 80)
print("⚖️ СУД НАД ПЕРЕМОЖЦЕМ: OLS vs RLM (ПОВНИЙ РОЗБІР)")
print("=" * 80)

# Формуємо змінні для моделі-переможця
# Додаємо константу до списку імен для красивого виводу
vars_winner = ['ln_K_c', 'ln_L_c', 'SC_Part', 'SC_Link']
X_winner = sm.add_constant(df_reg[vars_winner])
y = df_reg['ln_Y']

# 1. OLS (Базова модель)
mod_ols = sm.OLS(y, X_winner).fit()

# 2. RLM (Робастна перевірка)
mod_rlm = sm.RLM(y, X_winner, M=sm.robust.norms.HuberT()).fit()

# Заголовок таблиці
print(f"{'Variable':<15} | {'OLS Coef':<10} | {'OLS P-val':<10} | {'RLM Coef':<10} | {'RLM P-val':<10} | {'Verdict'}")
print("-" * 85)

# Проходимо по всіх змінних (включаючи константу 'const')
all_vars = ['const'] + vars_winner

for var in all_vars:
    # OLS дані
    coef_ols = mod_ols.params[var]
    p_ols = mod_ols.pvalues[var]

    # RLM дані
    coef_rlm = mod_rlm.params[var]
    p_rlm = mod_rlm.pvalues[var]

    # Вердикт (Стійкість значущості)
    # Якщо була значуща в OLS і залишилась в RLM -> Стійка
    # Якщо не була -> Не значуща
    if p_ols < 0.05 and p_rlm < 0.05:
        verdict = "✅ Стійкий"
    elif p_ols < 0.05 and p_rlm >= 0.05:
        verdict = "⚠️ Зник (Фейк?)"
    elif p_ols >= 0.05 and p_rlm < 0.05:
        verdict = "🚀 З'явився!"
    else:
        verdict = "❌ Не значущий"

    print(f"{var:<15} | {coef_ols:>8.3f}   | {p_ols:>8.4f}   | {coef_rlm:>8.3f}   | {p_rlm:>8.4f}   | {verdict}")

print("-" * 85)

# Перевірка ваги України
if 'UA' in df_reg['Country'].values:
    ua_weight = mod_rlm.weights[df_reg['Country'] == 'UA'].values[0]
    print(f"🕵️‍♀️ RLM Weight for Ukraine (UA): {ua_weight:.2f}")
    if ua_weight < 0.8:
        print("   -> Україна визначена як сильний викид (Outlier). Її вплив зменшено.")
    else:
        print("   -> Україна вважається типовою країною в цій моделі.")


# # ---------------------------------------------------------------------
# # ПЕРЕВІРКА ЕКОНОМНОЇ МОДЕЛІ (тільки Активість) ПРОТИ НАЙКРАЩОЇ МОДЕЛІ
# # ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("⚖️ BATTLE: PARTICIPATION ONLY vs PARTICIPATION + LINKING")
print("=" * 80)

# --- МОДЕЛЬ 1: Тільки Participation ---
vars_part = ['ln_K_c', 'ln_L_c', 'SC_Part']
X_part = sm.add_constant(df_reg[vars_part])
mod_part_ols = sm.OLS(y, X_part).fit()
mod_part_rlm = sm.RLM(y, X_part, M=sm.robust.norms.HuberT()).fit()

# --- МОДЕЛЬ 2: Переможець (Part + Linking) ---
vars_win = ['ln_K_c', 'ln_L_c', 'SC_Part', 'SC_Link']
X_win = sm.add_constant(df_reg[vars_win])
mod_win_ols = sm.OLS(y, X_win).fit()
mod_win_rlm = sm.RLM(y, X_win, M=sm.robust.norms.HuberT()).fit()


# Функція для красивого виводу одного рядка
def get_row(var_name, mod1, mod2):
    # Model 1 (Part Only)
    if var_name in mod1.params:
        c1 = f"{mod1.params[var_name]:.3f}"
        p1 = f"{mod1.pvalues[var_name]:.4f}"
    else:
        c1, p1 = "-", "-"

    # Model 2 (Winner)
    if var_name in mod2.params:
        c2 = f"{mod2.params[var_name]:.3f}"
        p2 = f"{mod2.pvalues[var_name]:.4f}"
    else:
        c2, p2 = "-", "-"

    return f"{var_name:<10} | {c1:>6} ({p1}) | {c2:>6} ({p2})"


print(f"{'Variable':<10} | {'Only Part (RLM)':<15} | {'Part+Link (RLM)':<15}")
print("-" * 55)
print(get_row('const', mod_part_rlm, mod_win_rlm))
print(get_row('ln_K_c', mod_part_rlm, mod_win_rlm))
print(get_row('ln_L_c', mod_part_rlm, mod_win_rlm))
print(get_row('SC_Part', mod_part_rlm, mod_win_rlm))
print(get_row('SC_Link', mod_part_rlm, mod_win_rlm))
print("-" * 55)

# Порівняння якості (AIC, R2) для OLS (бо в RLM R2 специфічний)
print(f"Adj. R2 (OLS):   {mod_part_ols.rsquared_adj:.4f}          | {mod_win_ols.rsquared_adj:.4f}")
print(f"AIC (OLS):       {mod_part_ols.aic:.2f}            | {mod_win_ols.aic:.2f}")

# Вердикт по Україні
w1 = mod_part_rlm.weights[df_reg['Country'] == 'UA'].values[0]
w2 = mod_win_rlm.weights[df_reg['Country'] == 'UA'].values[0]
print(f"UA Weight:       {w1:.2f}             | {w2:.2f}")
# # ---------------------------------------------------------
# # ЕТАП III: ТУРНІР ФАКТОРІВ (HORSE RACE) - RLM based
# # ---------------------------------------------------------
# print("\n" + "=" * 60)
# print("ЕТАП III: ТУРНІР ФАКТОРІВ (HORSE RACE) - RLM based")
# print("=" * 60)
#
# race_results = []
#
# # Список моделей для тесту
# models_to_test = [
#     (['SC_Part'], 'Participation'),
#     (['SC_Link'], 'Linking'),
#     (['SC_Brid'], 'Bridging'),
#     (['SC_Link_STD'], 'Polarization'),
#     (['SC_Part', 'SC_Link'], 'Part + Linking'),
#     (['SC_Part', 'SC_Link_STD'], 'Part + Polarization'),  # Key Model
#     (['SC_Part', 'SC_Brid'], 'Part + Bridging')
# ]
#
# print(f"{'Model':<20} | {'Pseudo R2':<10} | {'AIC':<10} | {'Sig. Vars'}")
# print("-" * 60)
#
# best_r2 = -1
# best_model_res = None
# best_model_name = ""
#
# for vars_list, name in models_to_test:
#     # Формуємо X
#     current_vars = base_vars + vars_list
#     X_curr = sm.add_constant(df_reg[current_vars])
#
#     # Будуємо RLM
#     mod = sm.RLM(y, X_curr, M=sm.robust.norms.HuberT()).fit()
#
#     # Метрики
#     p_r2 = get_pseudo_r2(y, mod.fittedvalues)
#     # AIC для RLM розраховуємо вручну або беремо з OLS-аналога для порівняння
#     # Для простоти візьмемо AIC з OLS на тих же змінних, бо statsmodels RLM.aic специфічний
#     mod_ols_proxy = sm.OLS(y, X_curr).fit()
#     aic = mod_ols_proxy.aic
#
#     # Перевірка значущості доданих змінних
#     sig_str = []
#     for v in vars_list:
#         if mod.pvalues[v] < 0.05:
#             sig_str.append(f"{v}✅")
#         else:
#             sig_str.append(f"{v}❌")
#
#     print(f"{name:<20} | {p_r2:.4f}     | {aic:.1f}      | {', '.join(sig_str)}")
#
#     if p_r2 > best_r2:
#         best_r2 = p_r2
#         best_model_res = mod
#         best_model_name = name
#         best_vars = vars_list
#
# print(f"\n🏆 ПЕРЕМОЖЕЦЬ: {best_model_name} (R2={best_r2:.4f})")
# print(best_model_res.summary())

# ---------------------------------------------------------
# ЕТАП IV: КРАШ-ТЕСТИ (ROBUSTNESS CHECKS) - DETAIL VIEW
# ---------------------------------------------------------
print("\n" + "=" * 80)
print("🛡️ ЕТАП IV: КРАШ-ТЕСТИ (ROBUSTNESS CHECKS)")
print("Мета: Перевірити, чи 'виживе' Активність при додаванні контрольних змінних.")
print("=" * 80)

# Визначаємо змінні (Жорстко задаємо переможця, бо ми його знаємо з попереднього етапу)
base_vars = ['ln_K_c', 'ln_L_c']
winner_social_vars = ['SC_Part', 'SC_Link']  # Тільки соціальні!
full_winner_vars = base_vars + winner_social_vars

# Список контрольних змінних для окремих тестів
controls_to_test = [
    ('Post_Soviet', 'Dummy: Post-Socialist Background'),
    ('Urban_Rate', 'Variable: Urbanization Rate')
]

y = df_reg['ln_Y']

for control_var, control_name in controls_to_test:
    print("\n" + "-" * 60)
    print(f">>> ТЕСТ КОНТРОЛЮ: {control_name}")
    print("-" * 60)

    # 1. Перевіряємо, чи є дані
    if control_var not in df_reg.columns:
        print(f"❌ Змінна {control_var} відсутня в даних.")
        continue

    # 2. Формуємо модель: База + Переможець + Контроль
    current_vars = full_winner_vars + [control_var]
    X_test = sm.add_constant(df_reg[current_vars])

    # 3. Будуємо OLS
    mod_robust = sm.OLS(y, X_test).fit()

    # 4. ВИВОДИМО ПОВНИЙ ЗВІТ
    print(mod_robust.summary())

    # 5. ШВИДКИЙ АНАЛІЗ "ВИЖИВАННЯ"
    print(f"\n🕵️‍♀️ АНАЛІЗ ВИЖИВАННЯ ({control_name}):")

    # Чи значимий сам контроль?
    ctrl_p = mod_robust.pvalues[control_var]
    if hasattr(ctrl_p, 'item'): ctrl_p = ctrl_p.item()  # Fix for ambiguous truth value

    if ctrl_p < 0.05:
        print(f"⚠️ Контрольна змінна {control_var} ЗНАЧУЩА (P={ctrl_p:.4f}). Це сильний конкурент!")
    else:
        print(
            f"✅ Контрольна змінна {control_var} незначуща (P={ctrl_p:.4f}). Вона не пояснює ВВП краще за нашу модель.")

    # Чи вижили соціальні фактори?
    survived = True
    for v in winner_social_vars:
        if v in mod_robust.pvalues:
            p_val = mod_robust.pvalues[v]
            if hasattr(p_val, 'item'): p_val = p_val.item()  # Fix for ambiguous truth value

            if p_val < 0.05:
                print(f"   -> {v}: ✅ ЖИВИЙ (P={p_val:.4f})")
            else:
                print(f"   -> {v}: 💀 ВБИТИЙ (P={p_val:.4f}) -> {control_var} пояснює ефект замість нього.")
                survived = False
        else:
            print(f"   -> {v}: ❌ ПОМИЛКА: Змінна випала з моделі.")

    if survived:
        print("\n🎉 ВИСНОВОК: Модель пройшла цей краш-тест успішно!")
    else:
        print("\n🚨 ВИСНОВОК: Модель провалила тест. Контрольна змінна 'з'їла' значущість соціального капіталу.")
# ---------------------------------------------------------
# ПРОГНОСТИЧНИЙ ТЕСТ (2021) - ВИПРАВЛЕНИЙ
# ---------------------------------------------------------
print("\n" + "=" * 80)
print("🔮 ПРОГНОСТИЧНИЙ СТРЕС-ТЕСТ (2021 РІК)")
print("=" * 80)

# 1. Жорстко фіксуємо змінні моделі-переможця
# (Щоб уникнути помилок з попередніх циклів)
final_model_vars = ['ln_K_c', 'ln_L_c', 'SC_Part', 'SC_Link']

# 2. Перенавчаємо модель "начисто" (для гарантії структури)
# Це та сама модель-переможець, просто ми оновлюємо об'єкт
X_train = sm.add_constant(df_reg[final_model_vars])
y_train = df_reg['ln_Y']
mod_final = sm.OLS(y_train, X_train).fit()

print(f"Модель для тесту навчена на змінних: {final_model_vars}")

# 3. Готуємо дані 2021 року
df_stress = df_reg.dropna(subset=['ln_Y_2021']).copy()
actual_2021 = df_stress['ln_Y_2021']

if len(df_stress) > 0:
    # Формуємо X для прогнозу (Ті самі змінні + константа)
    X_stress = sm.add_constant(df_stress[final_model_vars])

    # 4. Прогноз
    pred_2021 = mod_final.predict(X_stress)

    # 5. Оцінка
    corr_2021 = np.corrcoef(actual_2021, pred_2021)[0, 1]
    r2_stress = corr_2021 ** 2

    print(f"Кількість країн для тесту: {len(df_stress)}")
    print(f"Кореляція (Прогноз 2019 vs Факт 2021): {corr_2021:.3f}")
    print(f"Predictive R2: {r2_stress:.3f}")

    # print(mod_final.summary())

    # Розрахунок MAPE (Середня абсолютна помилка у %)
    # Оскільки у нас логарифми, треба повернутись до реальних грошей через exp()
    y_true_real = np.exp(actual_2021)
    y_pred_real = np.exp(pred_2021)

    mape = np.mean(np.abs((y_true_real - y_pred_real) / y_true_real)) * 100

    print(f"MAPE (Середня помилка прогнозу): {mape:.2f}%")

    if r2_stress > 0.5:
        print("✅ УСПІХ: Модель гарно прогнозує навіть пост-ковідний рік.")
    else:
        print("⚠️ ПРОВАЛ: У 2021 році працювали інші закони (COVID), модель 2019 року не впоралась.")
else:
    print("❌ Немає даних для тесту 2021.")
# # ---------------------------------------------------------
# # ЕТАП V: ФІНАЛЬНА ВІЗУАЛІЗАЦІЯ
# # ---------------------------------------------------------
# print("\n" + "=" * 60)
# print("ЕТАП V: ФІНАЛЬНИЙ ГРАФІК")
# print("=" * 60)
#
# plt.figure(figsize=(10, 6))
#
# # Точки
# plt.scatter(y, base_model.fittedvalues, color='red', alpha=0.5, label='Базова Модель', s=80)
# plt.scatter(y, best_model_res.fittedvalues, color='green', alpha=0.8, label=f'Фінальна Модель ({best_model_name})', s=80)
#
# # Діагональ
# plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', linewidth=2, label='Perfect Fit')
#
# # З'єднувальні лінії (показують покращення)
# for i in range(len(y)):
#     plt.plot([y[i], y[i]], [base_model.fittedvalues[i], best_model_res.fittedvalues[i]], 'gray', alpha=0.3)
#
# plt.title('Вплив Соціальної Згуртованості: Базова Модель vs Фінальна Модель')
# plt.xlabel('Емпіричний ВВП (Log)')
# plt.ylabel('Прогнозований ВВП (Log)')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.show()

# ---------------------------------------------------------
# ЕТАП V: ФІНАЛЬНА ВІЗУАЛІЗАЦІЯ (ГРАФІК 2 - SMART LABELS)
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("ЕТАП V: ФІНАЛЬНИЙ ГРАФІК")
print("=" * 60)

plt.figure(figsize=(12, 8))

# 1. Точки
# Базова (червона, напівпрозора)
plt.scatter(y, base_model.fittedvalues, color='red', alpha=0.25, label='Базова (K+L)', s=60)
# Фінальна (зелена, чітка)
plt.scatter(y, best_model_res.fittedvalues, color='green', alpha=0.9, label=f'Фінальна ({best_model_name})', s=100)

# 2. Діагональ
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', linewidth=1.5, label='Perfect Fit')

# 3. З'єднувальні лінії
for i in range(len(y)):
    plt.plot([y.iloc[i], y.iloc[i]],
             [base_model.fittedvalues.iloc[i], best_model_res.fittedvalues.iloc[i]],
             'gray', alpha=0.2)

# 4. РОЗУМНІ ПІДПИСИ (Тільки для фінальної моделі)
# Список країн, які ми хочемо бачити обов'язково
priority_countries = ['UA', 'DE', 'FR', 'PL', 'CZ', 'RO', 'BG', 'LU', 'IE', 'NL', 'ES', 'IT', 'SE', 'FI']


# Допоміжна функція для перевірки накладання (проста)
def is_too_close(val, others, threshold=0.05):
    for o in others:
        if abs(val - o) < threshold: return True
    return False


used_y_positions = []

for i in range(len(y)):
    country = df_reg['Country'].iloc[i]
    x_pos = y.iloc[i]
    y_pos = best_model_res.fittedvalues.iloc[i]  # Зелена точка

    # Визначаємо, чи це "далека" точка (аутлаєр)
    residual = abs(x_pos - y_pos)
    is_outlier = residual > 0.15  # Поріг для підпису аутлаєрів

    # Підписуємо тільки пріоритетні або аутлаєрів, щоб не було "каші"
    if country in priority_countries or is_outlier:

        # Визначаємо зміщення (верх/низ) залежно від того, де точка відносно діагоналі
        # Якщо точка НИЖЧЕ діагоналі -> підпис знизу
        # Якщо ВИЩЕ -> підпис зверху
        if y_pos < x_pos:
            offset = -0.06
            va = 'top'
        else:
            offset = 0.04
            va = 'bottom'

        # Додатковий зсув для України, щоб виділити
        if country == 'UA':
            font_weight = 'bold'
            font_size = 11
            color = 'red'
            bbox = dict(facecolor='white', alpha=0.8, edgecolor='red')
        else:
            font_weight = 'normal'
            font_size = 9
            color = 'darkgreen'
            bbox = dict(facecolor='white', alpha=0.5, edgecolor='none', pad=0.5)

        plt.text(x_pos, y_pos + offset, country,
                 fontsize=font_size, ha='center', va=va,
                 fontweight=font_weight, color=color, bbox=bbox)

# Отримуємо R2 для заголовка (безпечно)
base_r2 = base_model.rsquared_adj if hasattr(base_model, 'rsquared_adj') else 0
best_r2 = best_model_res.rsquared_adj if hasattr(best_model_res, 'rsquared_adj') else 0

plt.title(f'Вплив Соціальної Згуртованості: Покращення Прогнозу\nAdj. R²: {base_r2:.3f} ➝ {best_r2:.3f}')
plt.xlabel('Емпіричний ВВП (Log)')
plt.ylabel('Прогнозований ВВП (Log)')
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\n🎉 Аналіз завершено.")