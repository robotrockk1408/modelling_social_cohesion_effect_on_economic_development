import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ---------------------------------------------------------
file_path = r'D:\SC_GRP\git_clone\data\analysis\Social_Cohesion_Country_Level.csv'

try:
    df = pd.read_csv(file_path)
    print("✅ Дані завантажено.")
except FileNotFoundError:
    print(f"❌ Файл не знайдено: {file_path}")
    exit()

# Список змінних для аналізу
# Linking - рівень довіри
# Linking_std - поляризація (розкид)
variables = ['Linking', 'Linking_std', 'Bridging', 'Participation', 'Civic']

# Красиві назви для графіку
labels = [
    'Linking\n(Довіра до інституцій)',
    'Polarization\n(Поляризація)',
    'Bridging\n(Відкритість)',
    'Participation\n(Громад. активність)',
    'Civic Norms\n(Суспільна мораль)'
]

# Перевірка колонок
if not all(col in df.columns for col in variables):
    print(f"⚠️ Помилка: Не всі колонки знайдені. Доступні: {df.columns.tolist()}")
    exit()

# ---------------------------------------------------------
# 2. НОРМАЛІЗАЦІЯ ДАНИХ (Min-Max Scaling)
# ---------------------------------------------------------
# Щоб поляризація (яка має малі значення) була видна на графіку 0-1,
# ми нормалізуємо ВСІ колонки відносно min/max по всій вибірці країн.

scaler = MinMaxScaler()
# Створюємо тимчасовий датафрейм з нормалізованими даними
df_scaled = df.copy()
df_scaled[variables] = scaler.fit_transform(df[variables])

print("\n--- Діапазони значень до нормалізації ---")
print(df[variables].agg(['min', 'max', 'mean']).T)

# ---------------------------------------------------------
# 3. РОЗРАХУНОК ПРОФІЛІВ (УКРАЇНА vs ЄС)
# ---------------------------------------------------------

# Розрахунок по нормалізованих даних
ua_data = df_scaled[df_scaled['Country'] == 'UA'][variables].mean()
eu_data = df_scaled[df_scaled['Country'] != 'UA'][variables].mean()

# ---------------------------------------------------------
# 4. ПОБУДОВА РАДАРУ
# ---------------------------------------------------------
N = len(variables)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

values_ua = ua_data.tolist() + ua_data.tolist()[:1]
values_eu = eu_data.tolist() + eu_data.tolist()[:1]

plt.figure(figsize=(10, 10))
ax = plt.subplot(111, polar=True)

# Зсув початку (щоб Linking був зверху)
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# Підписи осей
plt.xticks(angles[:-1], labels, color='black', size=11, weight='bold')

# Y-grid
ax.set_rlabel_position(0)
plt.yticks([0.25, 0.5, 0.75], ["25%", "50%", "75%"], color="grey", size=9)
plt.ylim(0, 1)

# --- ЄС (Синій) ---
ax.plot(angles, values_eu, linewidth=2, linestyle='dashed', label='EU Average', color='#0055A4')
ax.fill(angles, values_eu, '#0055A4', alpha=0.1)

# --- УКРАЇНА (Жовтий) ---
# Тут я пропоную яскравий колір, щоб показати "спалахи"
ax.plot(angles, values_ua, linewidth=3, linestyle='solid', label='Ukraine', color='#FFD700')
ax.fill(angles, values_ua, '#FFD700', alpha=0.2)

# Легенда
plt.legend(loc='upper right', bbox_to_anchor=(0.05, 0.15), fontsize=12)
plt.title('Діагностика соціальної згуртованості', size=14, weight='bold', y=1.08)

plt.tight_layout()
plt.show()