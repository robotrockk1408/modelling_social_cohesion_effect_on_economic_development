import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy.linalg import cholesky
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_white, het_arch
import os

# =================================================================
# ПІДГОТОВКА ДАНИХ
# =================================================================
file_path = "data/analysis_ch_3/TVAR_READY_DATASET.csv"
df = pd.read_csv(file_path)

# Залишаємо період реальних даних (2004 - 2024) і прибираємо NaN
df = df[(df['year'] >= 2004) & (df['year'] <= 2024)].dropna().reset_index(drop=True)

# ПОРЯДОК ЗМІННИХ ВАЖЛИВИЙ ДЛЯ ХОЛЕЦЬКОГО!
# 1. Інституції (найповільніші) -> 2. Бондинг -> 3. ВВП (найшвидший)
endog_vars = ['inst_dynamic', 'bond_cycle', 'gdp_growth']

# Формуємо матриці для поточного (Y) та попереднього (X_lag) років
Y = df[endog_vars].iloc[1:].values
X_lag = df[endog_vars].iloc[:-1].values
q = df['bond_cycle'].iloc[1:].values
years_valid = df['year'].iloc[1:].values

# Наш знайдений поріг
gamma = 0.0687

# Індекси років для Режимів
idx_r1 = np.where(q <= gamma)[0]  # Режим 1: Модернізація/Стабілізація
idx_r2 = np.where(q > gamma)[0]  # Режим 2: Криза/Виживання

# =================================================================
# КРОК 1.
# ЗАДАЧА 1: Оцінка лінійної VAR та TVAR (для розрахунку залишків)
# =================================================================
# 1. Лінійна VAR (Базова модель)
model_lin = LinearRegression(fit_intercept=True).fit(X_lag, Y)
res_lin = Y - model_lin.predict(X_lag)
ssr_lin = np.sum(res_lin ** 2)  # Сума квадратів залишків лінійної моделі

# 2. TVAR (Наша порогова модель)
model_r1 = LinearRegression(fit_intercept=True).fit(X_lag[idx_r1], Y[idx_r1])
model_r2 = LinearRegression(fit_intercept=True).fit(X_lag[idx_r2], Y[idx_r2])

# Реконструюємо повний ряд залишків TVAR у хронологічному порядку
res_tvar = np.zeros_like(Y)
res_tvar[idx_r1] = Y[idx_r1] - model_r1.predict(X_lag[idx_r1])
res_tvar[idx_r2] = Y[idx_r2] - model_r2.predict(X_lag[idx_r2])
ssr_tvar = np.sum(res_tvar ** 2)  # Сума квадратів залишків TVAR

# =================================================================
# ЗАДАЧА 2 та 6: Тестування нелінійності (LR-тест та Sup-Wald/F-статистика)
# =================================================================
T = len(Y)  # Кількість спостережень (20)
K = Y.shape[1]  # Кількість рівнянь (3)
p_per_eq = K + 1  # Параметрів на рівняння (3 лаги + константа = 4)

# Ступені свободи для F-тесту системи
df1 = p_per_eq * K  # Кількість додаткових параметрів у TVAR (обмеження)
df2 = T * K - 2 * df1  # Залишкові ступені свободи (60 - 24 = 36)

# F-статистика (Аналог Sup-Wald для оптимального порогу)
F_stat = ((ssr_lin - ssr_tvar) / df1) / (ssr_tvar / df2)
p_val_f = 1 - stats.f.cdf(F_stat, df1, df2)

# Тест відношення правдоподібності (Likelihood Ratio Test, LR)
# Рахуємо через детермінанти коваріаційних матриць (з Ridge-захистом від сингулярності)
Sigma_lin = np.cov(res_lin.T) + np.eye(K) * 1e-5
Sigma_tvar = np.cov(res_tvar.T) + np.eye(K) * 1e-5

det_lin = np.linalg.det(Sigma_lin)
det_tvar = np.linalg.det(Sigma_tvar)

LR_stat = T * (np.log(det_lin) - np.log(det_tvar))
p_val_lr = 1 - stats.chi2.cdf(LR_stat, df1)

print("\n[РІВЕНЬ 1] ВАЛІДАЦІЯ НЕЛІНІЙНОСТІ (VAR vs TVAR)")
print(f"SSR Лінійної VAR : {ssr_lin:.4f}")
print(f"SSR Моделі TVAR  : {ssr_tvar:.4f} (Похибка зменшилась!)")
print("-" * 40)
print(f"F-статистика (Sup-Wald): {F_stat:.4f} | p-value = {p_val_f:.4f}")
print(f"LR-статистика          : {LR_stat:.4f} | p-value = {p_val_lr:.4f}")

if p_val_lr < 0.1:
    print(">> ВИСНОВОК: TVAR статистично КРАЩА за лінійну VAR. Нелінійність підтверджено.")
else:
    print(">> ВИСНОВОК: Недостатньо доказів для відхилення лінійності (типово для малих вибірок).")

# =================================================================
# ЗАДАЧА 3 та 4: Діагностика залишків TVAR (Автокореляція та Гетероскедастичність)
# =================================================================
print("\n[РІВЕНЬ 2] ДІАГНОСТИКА ЗАЛИШКІВ TVAR (по рівняннях)")
X_with_const = sm.add_constant(X_lag)  # Для тесту Вайта

for i, var_name in enumerate(endog_vars):
    print(f"\n--- Рівняння: {var_name} ---")
    residuals = res_tvar[:, i]

    # 3. Тест Льюнга-Бокса (Автокореляція)
    # H0: Відсутня автокореляція залишків (це добре)
    lb_res = acorr_ljungbox(residuals, lags=[1])
    lb_stat = lb_res['lb_stat'].iloc[0]
    lb_pval = lb_res['lb_pvalue'].iloc[0]

    print(f"Ljung-Box Test (Автокореляція) : Stat = {lb_stat:.3f}, p-value = {lb_pval:.4f}")
    if lb_pval > 0.05:
        print("  ✓ Залишки є білим шумом (Автокореляції немає)")
    else:
        print("  ! Увага: Присутня автокореляція")

    # 4a. Тест Вайта (Гетероскедастичність)
    # H0: Дисперсія стала (це добре)
    try:
        white_stat, white_pval, _, _ = het_white(residuals, X_with_const)
        print(f"White Test (Гетероскедаст.)    : Stat = {white_stat:.3f}, p-value = {white_pval:.4f}")
        if white_pval > 0.05:
            print("  ✓ Дисперсія стала (Гомоскедастичність підтверджено)")
        else:
            print("  ! Увага: Присутня гетероскедастичність")
    except Exception as e:
        print("  ! Тест Вайта не вдалося розрахувати (брак ступенів свободи).")

    # 4b. Тест ARCH (Авторегресійна гетероскедастичність)
    # Альтернатива тесту Вайта для часових рядів
    arch_stat, arch_pval, _, _ = het_arch(residuals, nlags=1)
    print(f"ARCH Test  (Гетероскедаст.)    : Stat = {arch_stat:.3f}, p-value = {arch_pval:.4f}")
    if arch_pval > 0.05:
        print("  ✓ ARCH-ефектів не виявлено")
    else:
        print("  ! Увага: Знайдено ARCH-ефекти")
# =================================================================
# КРОК 2: ФУНКЦІЯ РОЗРАХУНКУ OIRF (Orthogonalized IRF)
# =================================================================
def compute_oirf(X, Y, horizon=10):
    """
    Авторська функція розрахунку Ортогоналізованих IRF для розірваних часових рядів
    з вбудованим захистом від сингулярності матриць (Ridge adjustment).
    """
    # 1. Оцінка матриці коефіцієнтів (VAR 1 лаг) через МНК (OLS)
    model = LinearRegression(fit_intercept=True)
    model.fit(X, Y)
    Phi = model.coef_  # Матриця переходу 3x3

    # 2. Розрахунок залишків та коваріаційної матриці
    res = Y - model.predict(X)
    Sigma = np.cov(res.T)

    # 3. Декомпозиція Холецького (БЕЗПЕЧНИЙ БЛОК)
    try:
        # Намагаємося зробити стандартну декомпозицію
        P = cholesky(Sigma, lower=True)
    except np.linalg.LinAlgError:
        # Якщо матриця сингулярна (брак даних, як у Режимі 2),
        # додаємо мікроскопічний "шум" (1e-5) на діагональ.
        # Це рятує математику, не викривляючи економічний сенс.
        epsilon = 1e-5
        Sigma_safe = Sigma + np.eye(Sigma.shape[0]) * epsilon
        P = cholesky(Sigma_safe, lower=True)

    # 4. Симуляція імпульсного відгуку на horizon кроків
    irfs = np.zeros((horizon, 3, 3))
    irfs[0] = P  # Нульовий період - це миттєвий шок

    for h in range(1, horizon):
        irfs[h] = Phi @ irfs[h - 1]  # Множимо попередній стан на матрицю коефіцієнтів

    return irfs


# Рахуємо відгуки для обох режимів (на 10 років вперед)
horizon_years = 10
irf_r1 = compute_oirf(X_lag[idx_r1], Y[idx_r1], horizon=horizon_years)
irf_r2 = compute_oirf(X_lag[idx_r2], Y[idx_r2], horizon=horizon_years)

# =================================================================
# ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ
# =================================================================
# Ми хочемо подивитись, як ВВП (індекс 2) реагує на шок Інституцій (індекс 0)
# та на шок Бондингу (індекс 1)
resp_idx = 2  # gdp_growth

shock_inst_idx = 0  # inst_dynamic
shock_bond_idx = 1  # bond_cycle

# Витягуємо лінії відгуку
# Режим 1
resp_r1_to_inst = irf_r1[:, resp_idx, shock_inst_idx]
resp_r1_to_bond = irf_r1[:, resp_idx, shock_bond_idx]

# Режим 2
resp_r2_to_inst = irf_r2[:, resp_idx, shock_inst_idx]
resp_r2_to_bond = irf_r2[:, resp_idx, shock_bond_idx]

periods = np.arange(horizon_years)

# Будуємо графіки
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Графік 1: Відгук ВВП на покращення Інституцій
axes[0].plot(periods, resp_r1_to_inst, marker='o', color='blue', label='Режим 1 (Системна стійкість)', linewidth=2)
axes[0].plot(periods, resp_r2_to_inst, marker='s', color='red', linestyle='--', label='Режим 2 (Бондинговий дисбаланс)',
             linewidth=2)
axes[0].axhline(0, color='black', linewidth=1)
axes[0].set_title('Реакція ВВП на Інституційний шок (+1 SD)', fontsize=12)
axes[0].set_xlabel('Роки після реформи')
axes[0].set_ylabel('Відхилення темпу ВВП')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Графік 2: Відгук ВВП на шок Бондингу (закриття в сім'ї/мережі)
axes[1].plot(periods, resp_r1_to_bond, marker='o', color='blue', label='Режим 1 (Системна стійкість)', linewidth=2)
axes[1].plot(periods, resp_r2_to_bond, marker='s', color='red', linestyle='--', label='Режим 2 (Бондинговий дисбаланс)',
             linewidth=2)
axes[1].axhline(0, color='black', linewidth=1)
axes[1].set_title('Реакція ВВП на шок Бондингового капіталу (+1 SD)', fontsize=12)
axes[1].set_xlabel('Роки після шоку')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle('Функції імпульсного відгуку (OIRF) TVAR-моделі України', fontsize=16, y=1.05)
plt.tight_layout()
plt.show()