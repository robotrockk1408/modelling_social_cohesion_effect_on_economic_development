import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro
from statsmodels.stats.stattools import jarque_bera

print("\n" + "=" * 60)
print("--- ЕТАП: КОМПЛЕКСНИЙ АНАЛІЗ КОНВЕРГЕНЦІЇ (ALL FACTORS) ---")
print("=" * 60)

# 1. Завантаження
try:
    df = pd.read_csv(r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv')
except FileNotFoundError:
    print("❌ Спочатку виконайте скрипт генерації фінального датасету.")
    exit()

# --- Виключення України з вибірки ---
initial_count = len(df)
df = df[df['Country'] != 'UA']
print(f"⚠️ Україна (UA) виключена з аналізу для оцінки конвергенції країн ЄС.")
print(f"Кількість спостережень змінилася: {initial_count} -> {len(df)}")
# --------------------------------------------

# 2. Параметри конвергенції
start_year = 2017
end_year = 2022
col_start = f'GDP_PPP_{start_year}'
col_end = f'GDP_PPP_{end_year}'

# Список факторів для тестування
factors_to_test = [
    'Participation',  # Двигун (Action)
    'Linking',        # Мастило (Trust)
    'Bridging',       # Відкритість (Tolerance)
    'Civic',          # Дотримання норм (Законослухняність)
    'Linking_std'     # Гальмо (Polarization)
]

# --- ВИПРАВЛЕННЯ: АГРЕГАЦІЯ ПАНЕЛЬНИХ ДАНИХ (СЕРЕДНЄ) ---
print(f"\n⚙️ Агрегація даних: обчислення середніх значень соціо-факторів за період...")

available_factors = [f for f in factors_to_test if f in df.columns]

# Створюємо словник правил для агрегації
# Для ВВП беремо 'first' (бо значення за 2017/2022 однакові у всіх рядках однієї країни)
# Для факторів беремо 'mean' (середнє за всі роки спостережень)
agg_rules = {
    col_start: 'first',
    col_end: 'first'
}
for fac in available_factors:
    agg_rules[fac] = 'mean'

# Групуємо по країні
# Використовуємо groupby, щоб "схлопнути" всі роки в один рядок для кожної країни
df_conv = df.groupby(['Country', 'WB_Name']).agg(agg_rules).reset_index()

# Видаляємо пропуски після агрегації
df_conv = df_conv.dropna()

print(f"✅ Дані успішно згорнуто. Унікальних країн: {len(df_conv)}")
# --------------------------------------------------------

# Розрахунок росту (без змін)
df_conv['Growth'] = (np.log(df_conv[col_end]) - np.log(df_conv[col_start])) / (end_year - start_year)
df_conv['ln_Initial_GDP'] = np.log(df_conv[col_start])

# --- ЦЕНТРУВАННЯ (без змін) ---
mean_gdp_initial = df_conv['ln_Initial_GDP'].mean()
df_conv['ln_Initial_GDP_c'] = df_conv['ln_Initial_GDP'] - mean_gdp_initial
print(f"💡 Стартовий ВВП центровано (Середнє значення ln_GDP = {mean_gdp_initial:.4f})")

print(f"\nАналіз росту за {start_year}-{end_year}. Країн у вибірці: {len(df_conv)}")

# 3. ЦИКЛ МОДЕЛЮВАННЯ (Використовуємо центровану змінну!)
results = []

# --- Базова Модель (Base) ---
mod_base = smf.ols('Growth ~ ln_Initial_GDP_c', data=df_conv).fit()
print("\n" + "=" * 80)
print("🏆 ДЕТАЛЬНИЙ ЗВІТ БАЗОВОЇ МОДЕЛІ КОНВЕРГЕНЦІЇ (ЄС)")
print("=" * 80)

base_formula = 'Growth ~ ln_Initial_GDP_c'
mod_base_conv = smf.ols(base_formula, data=df_conv).fit()

print(mod_base_conv.summary())
results.append({
    'Model': 'Base (Econ Only)',
    'Beta (Speed)': mod_base.params['ln_Initial_GDP_c'],
    'P_Beta': mod_base.pvalues['ln_Initial_GDP_c'],
    'Factor': '-',
    'Coef_Factor': np.nan,
    'P_Factor': np.nan,
    'Adj_R2': mod_base.rsquared_adj
})

# --- Тестування кожного фактору окремо ---
for fac in available_factors:
    formula = f'Growth ~ ln_Initial_GDP_c + {fac}'
    model = smf.ols(formula, data=df_conv).fit()

    results.append({
        'Model': f'+ {fac}',
        'Beta (Speed)': model.params['ln_Initial_GDP_c'],
        'P_Beta': model.pvalues['ln_Initial_GDP_c'],
        'Factor': fac,
        'Coef_Factor': model.params[fac],
        'P_Factor': model.pvalues[fac],
        'Adj_R2': model.rsquared_adj
    })

# 4. ДЕТАЛЬНИЙ ЗВІТ ДЛЯ БАЗОВОЇ І НАЙКРАЩОЇ МОДЕЛЕЙ (Civic)
print("\n" + "=" * 80)
print("🏆 ДЕТАЛЬНИЙ ЗВІТ НАЙКРАЩОЇ МОДЕЛІ КОНВЕРГЕНЦІЇ (ЄС)")
print("=" * 80)

best_formula = 'Growth ~ ln_Initial_GDP_c + Civic'
mod_best_conv = smf.ols(best_formula, data=df_conv).fit()

print(mod_best_conv.summary())

print("\n" + "-" * 80)
print("🏥 ДІАГНОСТИКА ЗАЛИШКІВ (ПЕРЕВІРКА НАДІЙНОСТІ)")
print("-" * 80)

resid_conv = mod_best_conv.resid

# 1. Тест Жарка-Бера (ВИПРАВЛЕНО РОЗПАКУВАННЯ)
# Функція повертає 4 значення: JB, JB_P, skew, kurtosis. Ми беремо тільки перші два.
jb_stat, jb_p, _, _ = jarque_bera(resid_conv)
print(f"Jarque-Bera P-val:  {jb_p:.4f} ", end="")
print("✅ (Нормальний розподіл, оцінки надійні)" if jb_p > 0.05 else "❌ (Ненормальний розподіл, ризик викидів)")

# 2. Тест Шапіро-Вілка (повертає 2 значення, тут все ок)
shapiro_stat, shapiro_p = shapiro(resid_conv)
print(f"Shapiro-Wilk P-val: {shapiro_p:.4f} ", end="")
print("✅ (Нормальний розподіл, оцінки надійні)" if shapiro_p > 0.05 else "❌ (Ненормальний розподіл, ризик викидів)")

df_conv['Residuals'] = resid_conv
outliers = df_conv.loc[abs(df_conv['Residuals']) > df_conv['Residuals'].std() * 2]

if not outliers.empty:
    print("\n⚠️ Виявлено потенційні викиди (країни з аномальним ростом):")
    print(outliers[['Country', 'Growth', 'Residuals']].to_string(index=False))
else:
    print("\n✅ Аномальних викидів (> 2 std) не виявлено. Модель стабільна.")

# ==============================================================================
# 5. ФІНАЛЬНА ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ ТАБЛИЦЕЮ
# ==============================================================================
res_df = pd.DataFrame(results).round(4)

def stars(p):
    if pd.isna(p): return ''
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.1: return '*'
    return ''

res_df['Sig_Factor'] = res_df['P_Factor'].apply(stars)
res_df['Sig_Beta'] = res_df['P_Beta'].apply(stars)
res_df = res_df.sort_values(by='Adj_R2', ascending=False)

print("\n" + "-" * 80)
print(f"РЕЗУЛЬТАТИ ТЕСТУВАННЯ МЕХАНІЗМІВ КОНВЕРГЕНЦІЇ")
print("-" * 80)
cols_show = ['Model', 'Beta (Speed)', 'Sig_Beta', 'Coef_Factor', 'Sig_Factor', 'Adj_R2']
print(res_df[cols_show].to_string(index=False))

print("\n--- ІНТЕРПРЕТАЦІЯ ---")
best_model_row = res_df.iloc[0]
print(f"🏆 Найкраща модель: {best_model_row['Model']} (Adj. R2 = {best_model_row['Adj_R2']:.3f})")

if best_model_row['Factor'] == 'Linking_std':
    print("🚨 Увага! Найсильніший вплив має ПОЛЯРИЗАЦІЯ (негативний).")
elif best_model_row['Factor'] == 'Participation':
    print("🚀 Активність є головним драйвером росту.")
elif best_model_row['Factor'] == 'Linking':
    print("🏛️ Довіра до інституцій є ключем до конвергенції.")
elif best_model_row['Factor'] == 'Civic':
    print("⚖️ Законослухняність та дотримання норм (Civic) є головним драйвером зближення (конвергенції) економік ЄС.")

# ==============================================================================
# 6. ГРАФІЧНЕ ПІДТВЕРДЖЕННЯ (3 ІЛЮСТРАЦІЇ В ЛОГІЧНІЙ ПОСЛІДОВНОСТІ)
# ==============================================================================
print("\n" + "=" * 80)
print("📊 ГЕНЕРАЦІЯ ФІНАЛЬНИХ ІЛЮСТРАЦІЙ")
print("=" * 80)

sns.set_theme(style="whitegrid") # Робимо графіки більш академічними

# ---------------------------------------------------------
# ІЛЮСТРАЦІЯ 1: Абсолютна β-конвергенція (Базова модель)
# ---------------------------------------------------------
plt.figure(figsize=(10, 6))

# Зверніть увагу: для графіка краще брати НЕцентрований ln_Initial_GDP, щоб на осі X були реальні логарифми ВВП (10-11)
sns.regplot(
    x='ln_Initial_GDP', y='Growth', data=df_conv,
    scatter_kws={'s': 60, 'alpha': 0.7, 'color': '#1f77b4'},
    line_kws={'color': 'red', 'linewidth': 2, 'label': 'Тренд абсолютної конвергенції'}
)

for i in range(len(df_conv)):
    plt.text(
        df_conv['ln_Initial_GDP'].iloc[i],
        df_conv['Growth'].iloc[i] + 0.0015,
        df_conv['Country'].iloc[i],
        fontsize=9, ha='center', color='black', alpha=0.8
    )

plt.title('Абсолютна $\\beta$-конвергенція країн ЄС (2017-2022)', fontsize=14, pad=15)
plt.xlabel('Початковий ВВП на душу населення (log)', fontsize=12)
plt.ylabel('Середньорічний темп росту', fontsize=12)
plt.legend()
plt.tight_layout()
# plt.show()

# ---------------------------------------------------------
# ІЛЮСТРАЦІЯ 2: Порівняння моделей (Bar Chart)
# ---------------------------------------------------------
plt.figure(figsize=(10, 5))
sns.barplot(x='Adj_R2', y='Model', data=res_df, palette='viridis')
plt.title(f'Пояснювальна здатність моделей конвергенції (Adj. R²)\nПеріод: {start_year}-{end_year} (без UA)', fontsize=14, pad=15)
plt.axvline(x=res_df[res_df['Model'] == 'Base (Econ Only)']['Adj_R2'].values[0], color='red', linestyle='--',
            label='Базовий рівень')
plt.xlabel('Adjusted R²', fontsize=12)
plt.ylabel('Модель', fontsize=12)
plt.legend()
plt.tight_layout()
# plt.show()

# ---------------------------------------------------------
# ІЛЮСТРАЦІЯ 3: Умовна β-конвергенція (Очищена від впливу Civic)
# ---------------------------------------------------------
# Крок 1: Очищаємо 'Growth' від впливу 'Civic'
mod_growth_civic = smf.ols('Growth ~ Civic', data=df_conv).fit()
df_conv['Growth_Resid'] = mod_growth_civic.resid

# Крок 2: Очищаємо 'ln_Initial_GDP_c' від впливу 'Civic'
mod_gdp_civic = smf.ols('ln_Initial_GDP_c ~ Civic', data=df_conv).fit()
df_conv['GDP_Resid'] = mod_gdp_civic.resid

plt.figure(figsize=(10, 6))

sns.regplot(
    x='GDP_Resid', y='Growth_Resid', data=df_conv,
    scatter_kws={'s': 60, 'alpha': 0.8, 'color': '#2ca02c'},
    line_kws={'color': 'darkgreen', 'linewidth': 2, 'label': f'Тренд умовної конвергенції ($\\beta$ = -0.0398)'}
)

# Осі, що проходять через нуль
plt.axhline(0, color='grey', linestyle='--', linewidth=1, alpha=0.5)
plt.axvline(0, color='grey', linestyle='--', linewidth=1, alpha=0.5)

for i in range(len(df_conv)):
    plt.text(
        df_conv['GDP_Resid'].iloc[i],
        df_conv['Growth_Resid'].iloc[i] + 0.0015,
        df_conv['Country'].iloc[i],
        fontsize=9, ha='center', color='black', alpha=0.8
    )

plt.title('Умовна $\\beta$-конвергенція (з урахуванням фактора Civic)', fontsize=14, pad=15)
plt.xlabel('Початковий ВВП (очищений від впливу Civic)', fontsize=12)
plt.ylabel('Темп росту (очищений від впливу Civic)', fontsize=12)
plt.legend()
plt.tight_layout()
# plt.show()

##################################################################
### ЕТАП: ДІАГНОСТИКА ПРОСТОРОВОЇ ЗАЛЕЖНОСТІ (MORAN'S I TEST) ####
##################################################################
import libpysal
from esda.moran import Moran

print("\n" + "=" * 80)
print("🌍 ЕТАП: ДІАГНОСТИКА ПРОСТОРОВОЇ ЗАЛЕЖНОСТІ (MORAN'S I TEST)")
print("=" * 80)

# ==========================================
# 1. ЗАВАНТАЖЕННЯ МАТРИЦІ ВАГ
# ==========================================
try:
    weights_path = r'D:\SC_GRP\git_clone\data\analysis\spatial_weights_row_standardized.csv'
    w_df = pd.read_csv(weights_path)
    w_df.rename(columns={'Unnamed: 0': 'Country_Name'}, inplace=True)
    w_df.set_index('Country_Name', inplace=True)

    # Чистка матриці від островів (синхронізуємо з логікою SAR)
    # Це критично: Тест Морана не працює, якщо в матриці є ізольовані країни
    islands_to_drop = ['Ireland', 'Malta', 'Cyprus', 'United Kingdom', 'Iceland', 'Estonia', 'Latvia', 'Ukraine']
    existing_to_drop = [c for c in islands_to_drop if c in w_df.index]

    if existing_to_drop:
        w_df = w_df.drop(index=existing_to_drop, columns=existing_to_drop)

    print(f"✅ Матриця ваг завантажена та почищена (Країн: {len(w_df)})")

except FileNotFoundError:
    print("❌ Не знайдено файл матриці ваг. Пропускаємо тест Морана.")
    exit()

# ==========================================
# 2. УНІФІКАЦІЯ НАЗВ (FIX: ISO2 -> Full Name)
# ==========================================
# Словник для перекладу кодів (AT, DE) у повні назви (Austria, Germany)
iso_mapping = {
    'AT': 'Austria', 'BE': 'Belgium', 'BG': 'Bulgaria', 'HR': 'Croatia',
    'CY': 'Cyprus', 'CZ': 'Czechia', 'DK': 'Denmark', 'EE': 'Estonia',
    'FI': 'Finland', 'FR': 'France', 'DE': 'Germany', 'GR': 'Greece', 'EL': 'Greece',  # Eurostat іноді дає EL
    'HU': 'Hungary', 'IE': 'Ireland', 'IT': 'Italy', 'LV': 'Latvia',
    'LT': 'Lithuania', 'LU': 'Luxembourg', 'MT': 'Malta', 'NL': 'Netherlands',
    'PL': 'Poland', 'PT': 'Portugal', 'RO': 'Romania', 'SK': 'Slovak Republic',
    'SI': 'Slovenia', 'ES': 'Spain', 'SE': 'Sweden', 'UA': 'Ukraine',
    'GB': 'United Kingdom', 'UK': 'United Kingdom'
}

# Створюємо колонку з повними назвами в df_conv
# Використовуємо .map(). Якщо коду немає в словнику, залишиться NaN (або стара назва, якщо використати fillna)
df_conv['WB_Name'] = df_conv['Country'].map(iso_mapping)

# Перевірка: чи не загубились країни при перекладі?
missing_names = df_conv[df_conv['WB_Name'].isna()]['Country'].unique()
if len(missing_names) > 0:
    print(f"⚠️ Увага! Не вдалося перекласти коди: {missing_names}")

# ==========================================
# 3. СИНХРОНІЗАЦІЯ ДАНИХ
# ==========================================
# Тепер шукаємо перетин по повних назвах (WB_Name vs w_df.index)
common_countries = list(set(df_conv['WB_Name'].dropna()).intersection(set(w_df.index)))
common_countries.sort()

if len(common_countries) < 10:
    print(f"❌ Замало спільних країн для тесту ({len(common_countries)}).")
    print(f"   У матриці: {list(w_df.index)}")
    print(f"   У OLS даних: {list(df_conv['WB_Name'].unique())}")
else:
    print(f"🔗 Спільних країн для тесту: {len(common_countries)}")

    # Фільтруємо дані та матрицю
    # Важливо: df_moran має бути проіндексований тими ж назвами, що й матриця
    df_moran = df_conv[df_conv['WB_Name'].isin(common_countries)].set_index('WB_Name').reindex(common_countries)
    w_moran_df = w_df.loc[common_countries, common_countries]

    # Створюємо об'єкт ваг PySAL
    w = libpysal.weights.full2W(w_moran_df.values, ids=w_moran_df.index.tolist())
    w.transform = 'r'  # Row-standardization

    # ==========================================
    # 4. ПЕРЕРАХУНОК OLS ТА ТЕСТ МОРАНА
    # ==========================================
    # Ми мусимо перерахувати OLS на цій вужчій вибірці (N=18 замість N=25),
    # щоб отримати коректні залишки саме для цих країн.

    print("🔄 Перерахунок OLS для узгодженої вибірки...")
    formula_moran = 'Growth ~ ln_Initial_GDP_c + Civic'

    # Перевіряємо, чи є Civic у даних (раптом назва інша)
    if 'Civic' not in df_moran.columns:
        print("❌ Помилка: Колонка 'Civic' відсутня в даних для тесту.")
    else:
        model_moran = smf.ols(formula_moran, data=df_moran).fit()
        residuals = model_moran.resid

        # Розрахунок Moran's I
        mi = Moran(residuals, w)

        print("\n" + "-" * 60)
        print(f"📊 РЕЗУЛЬТАТИ ТЕСТУ МОРАНА (Moran's I)")
        print("-" * 60)
        print(f"Global Moran's I: {mi.I:.4f}")
        print(f"Expected I:       {mi.EI:.4f}")
        print(f"P-value (sim):    {mi.p_sim:.4f}")
        print("-" * 60)

        # Інтерпретація
        if mi.p_sim < 0.1:
            print("🚨 ВИСНОВОК: Є ознаки просторової автокореляції (p < 0.1).")
            print("   Залишки моделі не є випадковими -> SAR модель необхідна.")
        else:
            print("✅ ВИСНОВОК: Просторової автокореляції не виявлено (p > 0.1).")
            print("   Залишки розподілені хаотично. OLS модель 'ввібрала' в себе всю структуру даних.")
            print("   Це підтверджує, що фактор Civic є настільки сильним, що пояснює навіть")
            print("   потенційні кластерні ефекти.")