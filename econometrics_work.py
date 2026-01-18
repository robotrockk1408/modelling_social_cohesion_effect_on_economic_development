import pandas as pd
import wbdata
import datetime
import statsmodels.formula.api as smf
import numpy as np

print("\n" + "=" * 60)
print("--- ЕТАП 9: ROBUSTNESS CHECKS (КРАШ-ТЕСТИ МОДЕЛІ) - FIXED ---")
print("=" * 60)

# 1. Завантаження базового датасету
try:
    path = r'D:\SC_GRP\git_clone\data\analysis\Master_Dataset_Hybrid.csv'
    df = pd.read_csv(path)
    print(f"✅ Базові дані завантажено. N={len(df)}")
except FileNotFoundError:
    print("❌ Спочатку виконайте Крок 6!")
    exit()

# --- ВИПРАВЛЕННЯ: Відновлюємо WB_Name для злиття ---
iso2_to_wb_name = {
    'UA': 'Ukraine', 'DE': 'Germany', 'PL': 'Poland', 'CZ': 'Czechia',
    'SK': 'Slovak Republic', 'HU': 'Hungary', 'RO': 'Romania', 'SE': 'Sweden',
    'NL': 'Netherlands', 'DK': 'Denmark', 'FR': 'France', 'ES': 'Spain',
    'IT': 'Italy', 'PT': 'Portugal', 'BG': 'Bulgaria', 'HR': 'Croatia',
    'SI': 'Slovenia', 'AT': 'Austria', 'BE': 'Belgium', 'CY': 'Cyprus',
    'EE': 'Estonia', 'FI': 'Finland', 'IE': 'Ireland', 'LV': 'Latvia',
    'LT': 'Lithuania', 'LU': 'Luxembourg', 'MT': 'Malta', 'GB': 'United Kingdom'
}
df['WB_Name'] = df['Country'].map(iso2_to_wb_name)
# ----------------------------------------------------

# 2. Дозавантаження КОНТРОЛЬНИХ змінних
print("Завантаження контрольних змінних (Urbanization & Trade)...")

# Словник країн для запиту (ISO3)
iso2_to_iso3 = {
    'AT': 'AUT', 'BE': 'BEL', 'BG': 'BGR', 'HR': 'HRV', 'CY': 'CYP',
    'CZ': 'CZE', 'DK': 'DNK', 'EE': 'EST', 'FI': 'FIN', 'FR': 'FRA',
    'DE': 'DEU', 'GR': 'GRC', 'HU': 'HUN', 'IE': 'IRL', 'IT': 'ITA',
    'LV': 'LVA', 'LT': 'LTU', 'LU': 'LUX', 'MT': 'MLT', 'NL': 'NLD',
    'PL': 'POL', 'PT': 'PRT', 'RO': 'ROU', 'SK': 'SVK', 'SI': 'SVN',
    'ES': 'ESP', 'SE': 'SWE', 'UA': 'UKR', 'GB': 'GBR'
}
target_iso3 = [iso2_to_iso3[c] for c in df['Country'].unique() if c in iso2_to_iso3]

controls = {
    'SP.URB.TOTL.IN.ZS': 'Urban_Pop',  # Урбанізація (%)
    'NE.TRD.GNFS.ZS': 'Trade_Openness'  # Торгівля (% ВВП)
}

# Період
min_year = int(df['Year'].min())
max_year = int(df['Year'].max()) + 3
data_date = (datetime.datetime(min_year, 1, 1), datetime.datetime(max_year, 1, 1))

try:
    # Завантажуємо
    df_controls_raw = wbdata.get_dataframe(controls, country=target_iso3, date=data_date)

    # Обробка результату
    df_controls_raw.reset_index(inplace=True)
    df_controls_raw['date'] = df_controls_raw['date'].astype(int)
    # wbdata повертає колонку 'country' з повною назвою
    df_controls_raw.rename(columns={'date': 'Year', 'country': 'WB_Name'}, inplace=True)

    # Pivot (Wide format)
    df_ctrl_wide = df_controls_raw.pivot(index='WB_Name', columns='Year', values=list(controls.values()))

    # Сплющуємо назви колонок: Urban_Pop_2017
    df_ctrl_wide.columns = [f"{ind}_{year}" for ind, year in df_ctrl_wide.columns]
    df_ctrl_wide.reset_index(inplace=True)

    # Merge з основним датасетом
    # Тепер у обох є WB_Name, помилки не буде
    df_robust = pd.merge(df, df_ctrl_wide, on='WB_Name', how='left')
    print("✅ Контрольні змінні успішно додано.")

except Exception as e:
    print(f"⚠️ ПОМИЛКА завантаження контролів: {e}")
    # Якщо не вийшло, працюємо без них (але Тест 1 впаде)
    df_robust = df.copy()

# 3. Підготовка даних для регресії
reg_data = []

print("Формування матриці регресії...")
for idx, row in df_robust.iterrows():
    year = int(row['Year'])
    try:
        # Основні змінні
        gdp = row.get(f"GDP_PPP_{year}")
        k = row.get(f"Capital_Form_{year}")
        l = row.get(f"Labor_Part_{year}")
        h = row.get(f"Edu_Exp_{year}")

        # Контрольні (з перевіркою існування)
        urb = row.get(f"Urban_Pop_{year}", np.nan)
        trade = row.get(f"Trade_Openness_{year}", np.nan)

        # Майбутній ВВП (+2 роки)
        gdp_future = row.get(f"GDP_PPP_{year + 2}", np.nan)

        item = {
            'Country': row['Country'],
            'ln_Y': np.log(gdp) if pd.notna(gdp) and gdp > 0 else np.nan,
            'ln_Y_Future': np.log(gdp_future) if pd.notna(gdp_future) and gdp_future > 0 else np.nan,
            'ln_K': np.log(k) if pd.notna(k) and k > 0 else np.nan,
            'ln_L': np.log(l) if pd.notna(l) and l > 0 else np.nan,
            # Education: іноді там 0 або NaN, замінимо на small val або 0
            'ln_H': np.log(h) if pd.notna(h) and h > 0 else 0,

            # Controls
            'ln_Urb': np.log(urb) if pd.notna(urb) and urb > 0 else np.nan,

            # Social Cohesion Factors
            'SC_Part': row['Participation'],
            'SC_Conn': row['Connectedness']
        }

        # Post-Socialist Dummy
        post_soc_list = ['UA', 'PL', 'CZ', 'SK', 'HU', 'RO', 'BG', 'HR', 'SI', 'EE', 'LV', 'LT']
        item['Is_PostSoc'] = 1 if row['Country'] in post_soc_list else 0

        reg_data.append(item)
    except Exception as e:
        # print(f"Skip row: {e}")
        continue

df_reg = pd.DataFrame(reg_data)

# Чистимо базові пропуски (щоб хоча б основні моделі працювали)
df_reg.dropna(subset=['ln_Y', 'ln_K', 'ln_L', 'SC_Part'], inplace=True)
print(f"Дані підготовлено. Кількість спостережень: {len(df_reg)}")

# --- TEST 1: OMITTED VARIABLE BIAS (Controls) ---
print("\n" + "-" * 50)
print("TEST 1: Adding Urbanization (Control)")
print("-" * 50)

# Перевіряємо, чи є дані по урбанізації
if 'ln_Urb' in df_reg.columns and df_reg['ln_Urb'].notna().sum() > 10:
    try:
        mod_control = smf.ols('ln_Y ~ ln_K + ln_L + ln_H + ln_Urb + SC_Part', data=df_reg).fit()
        print(mod_control.summary())
    except Exception as e:
        print(f"Не вдалося побудувати модель: {e}")
else:
    print("⚠️ Пропущено (недостатньо даних по урбанізації)")

# --- TEST 2: POST-SOCIALIST DUMMY ---
print("\n" + "-" * 50)
print("TEST 2: Controlling for Region (Post-Socialist Dummy)")
print("-" * 50)
try:
    mod_dummy = smf.ols('ln_Y ~ ln_K + ln_L + Is_PostSoc + SC_Part', data=df_reg).fit()
    print(mod_dummy.summary())
except Exception as e:
    print(f"Error: {e}")

# --- TEST 3: INTERACTION EFFECT ---
print("\n" + "-" * 50)
print("TEST 3: Interaction (Participation * Connectedness)")
print("-" * 50)
try:
    mod_inter = smf.ols('ln_Y ~ ln_K + ln_L + SC_Part * SC_Conn', data=df_reg).fit()
    print(mod_inter.summary())
except Exception as e:
    print(f"Error: {e}")

# --- TEST 4: PREDICTING THE FUTURE ---
print("\n" + "-" * 50)
print("TEST 4: Predicting Future GDP (T+2)")
print("-" * 50)
df_future = df_reg.dropna(subset=['ln_Y_Future'])
if len(df_future) > 10:
    try:
        mod_future = smf.ols('ln_Y_Future ~ ln_K + ln_L + SC_Part', data=df_future).fit()
        print(mod_future.summary())
    except Exception as e:
        print(f"Error: {e}")
else:
    print("⚠️ Недостатньо даних для прогнозу майбутнього (мало записів з лагом).")