import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR
from sklearn.linear_model import LinearRegression

# 1. Завантаження даних
folder_path = "data/analysis_ch_3"
file_path = os.path.join(folder_path, "TVAR_READY_DATASET.csv")
df = pd.read_csv(file_path)

# =================================================================
# КРИТИЧНИЙ ФІКС: Обрізаємо історичний "шум" та екстраполяцію
# Залишаємо лише період реальних даних (2004 - 2024)
# =================================================================
df = df[(df['year'] >= 2004) & (df['year'] <= 2024)]

# Оскільки gdp_growth та inst_dynamic розраховані як diff(), перший рік (2004) містить NaN.
# Видаляємо його, залишається 20 спостережень (2005-2024).
df = df.dropna().reset_index(drop=True)

# Відбираємо наші 3 ендогенні змінні
endog_vars = ['gdp_growth', 'inst_dynamic', 'bond_cycle']
data = df[endog_vars]

print(f"Дані успішно завантажено. Кількість спостережень: {len(data)}")

# =================================================================
# ЕТАП 1: Вибір оптимального лагу для лінійної VAR
# =================================================================
model = VAR(data)
# Шукаємо оптимальний лаг (максимум перевіряємо до 2, бо вибірка мала)
lag_results = model.select_order(maxlags=2)
print("\n--- Оптимальний лаг за інформаційними критеріями ---")
print(lag_results.summary())

# Для річних даних та малої вибірки (20 років) лаг = 1 є стандартом де-факто.
p = 1

# =================================================================
# ЕТАП 2: Алгоритм Grid Search (Вдосконалений через ручні лаги OLS)
# =================================================================
print(f"\n--- Пошук порогу (Grid Search) ---")

# 1. Формуємо матриці Y (поточний рік) та X (попередній рік t-1)
# Беремо всі роки, починаючи з другого (бо для першого немає лагу)
Y = data.iloc[1:].values
X_lag = data.iloc[:-1].values

# Порогова змінна q (беремо 'bond_cycle' поточного року t)
q = data['bond_cycle'].iloc[1:].values
years_valid = df['year'].iloc[1:].values

# 2. Тримінг (Trimming 15%)
q_sorted = np.sort(q)
trim_percent = 0.15
trim_count = int(len(q) * trim_percent)
candidate_thresholds = q_sorted[trim_count:-trim_count]

best_gamma = None
min_ssr = np.inf

print(f"Кількість валідних спостережень з лагами: {len(Y)}")
print(f"Перевіряється {len(candidate_thresholds)} кандидатів-порогів...")

# Модель для розрахунку (звичайний OLS, який є ядром VAR)
ols = LinearRegression()

for gamma in candidate_thresholds:
    # Знаходимо індекси рядків для Режиму 1 та Режиму 2
    idx_r1 = np.where(q <= gamma)[0]
    idx_r2 = np.where(q > gamma)[0]

    # Перевірка на достатню кількість спостережень у режимі
    if len(idx_r1) < 5 or len(idx_r2) < 5:
        continue

    # Формуємо дані для Режиму 1 і рахуємо SSR
    X1, Y1 = X_lag[idx_r1], Y[idx_r1]
    ols.fit(X1, Y1)
    residuals1 = Y1 - ols.predict(X1)
    ssr1 = np.sum(residuals1 ** 2)  # Сума квадратів залишків по всіх 3 рівняннях

    # Формуємо дані для Режиму 2 і рахуємо SSR
    X2, Y2 = X_lag[idx_r2], Y[idx_r2]
    ols.fit(X2, Y2)
    residuals2 = Y2 - ols.predict(X2)
    ssr2 = np.sum(residuals2 ** 2)

    # Загальна похибка системи
    total_ssr = ssr1 + ssr2

    # Шукаємо мінімум
    if total_ssr < min_ssr:
        min_ssr = total_ssr
        best_gamma = gamma

print(f"\n[РЕЗУЛЬТАТ] Оптимальний поріг (Gamma) знайдено: {best_gamma:.4f}")

# =================================================================
# ЕТАП 3: Аналіз Режимів
# =================================================================
# Розбиваємо роки згідно з найкращим знайденим порогом
regime1_years = years_valid[q <= best_gamma].tolist()
regime2_years = years_valid[q > best_gamma].tolist()

print(f"\nРозбиття років по режимах:")
print(f"Режим 1 (Низький бондинг/Стабілізація, <= {best_gamma:.4f}): {len(regime1_years)} років")
print(regime1_years)
print(f"Режим 2 (Високий бондинг/Криза, > {best_gamma:.4f}): {len(regime2_years)} років")
print(regime2_years)

# Візуалізація результату
plt.figure(figsize=(10, 5))
plt.plot(years_valid, q, marker='o', label='Цикл Згуртованості (Bond_cycle)', color='black')
plt.axhline(y=best_gamma, color='r', linestyle='--', label=f'Оптимальний поріг: {best_gamma:.2f}')

plt.fill_between(years_valid, q, best_gamma, where=(q > best_gamma),
                 color='red', alpha=0.3, interpolate=True, label='Режим 2 (Виживання/Криза)')
plt.fill_between(years_valid, q, best_gamma, where=(q <= best_gamma),
                 color='blue', alpha=0.3, interpolate=True, label='Режим 1 (Модернізація)')

plt.title('Ідентифікація режимів TVAR (Відхилення від довгострокового тренду)', fontsize=14)
plt.xlabel('Рік')
plt.ylabel('HP-Цикл (Бондинг)')
plt.xticks(years_valid, rotation=45)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()