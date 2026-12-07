import os
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Фіксація генератора псевдовипадкових чисел для відтворюваності
random.seed(993)
np.random.seed(993)

# Створення папки для графіків
os.makedirs("graphics", exist_ok=True)


# =============================================================================
# БЛОК 1: Порівняння методів точкового оцінювання МоМ та MLE
# =============================================================================
def run_block_1():
    print("=== БЛОК 1: Порівняння МоМ vs MLE для Exp(0.04) ===")
    true_lambda = 0.04
    M = 1000  # Кількість повторних вибірок
    n_list = [5, 10, 20, 50, 100, 500, 1000, 5000, 10000]
    
    biases = []
    mses = []
    
    print(f"{'n':<8} | {'M[lambda_hat]':<14} | {'Bias':<12} | {'MSE':<12}")
    for n in n_list:
        # Генеруємо M вибірок по n елементів з Exp(0.04) (scale = 1 / 0.04 = 25)
        samples = np.random.exponential(1.0 / true_lambda, (M, n))
        
        # Оцінка lambda_hat = 1 / x_bar (збігається для МоМ та MLE)
        x_bars = np.mean(samples, axis=1)
        lambda_hats = 1.0 / x_bars
        
        mean_hat = np.mean(lambda_hats)
        bias = mean_hat - true_lambda
        mse = np.mean((lambda_hats - true_lambda) ** 2)
        
        biases.append(bias)
        mses.append(mse)
        print(f"{n:<8} | {mean_hat:<14.6f} | {bias:<12.6f} | {mse:<12.8f}")
        
    # Побудова графіків Bias та MSE від n
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(n_list, biases, marker='o', color='blue', label='Bias(lambda)')
    ax1.axhline(0, color='red', linestyle='--', label='Нульове зміщення')
    ax1.set_xscale('log')
    ax1.set_title("Зміщення оцінки Bias від обсягу вибірки n")
    ax1.set_xlabel("Обсяг вибірки n (log scale)")
    ax1.set_ylabel("Bias")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()
    
    ax2.plot(n_list, mses, marker='s', color='green', label='MSE(lambda)')
    ax2.set_xscale('log')
    ax2.set_title("Середньоквадратична похибка MSE від n")
    ax2.set_xlabel("Обсяг вибірки n (log scale)")
    ax2.set_ylabel("MSE")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("graphics/block1_bias_mse.png", dpi=300)
    plt.close()
    print("-> Графік збережено в graphics/block1_bias_mse.png\n")

# =============================================================================
# БЛОК 2: Варіант 2 (Довірчі інтервали для RAM сервера БД)
# =============================================================================
def run_block_2():
    print("=== БЛОК 2: Варіант 2 (Довірчі інтервали для RAM сервера БД) ===")
    n = 80
    mu_in = 2048.0
    S_in = 210.5
    
    # 1. Генерація синтетичної вибірки за N(2048.0, 210.5^2)
    sample = np.random.normal(mu_in, S_in, n)
    
    # 2. Точкові оцінки вибірки
    x_bar = np.mean(sample)
    S2 = np.var(sample, ddof=1)
    S = np.std(sample, ddof=1)
    df = n - 1  # Ступені свободи
    
    print(f"Точкові оцінки (n={n}): x_bar = {x_bar:.2f} МБ, S^2 = {S2:.2f}, S = {S:.2f} МБ")
    
    # 3 та 4. Довірчі інтервали для gamma = 0.95 та gamma = 0.99
    for gamma in [0.95, 0.99]:
        alpha = 1.0 - gamma
        
        # ДІ для математичного сподівання mu (t-розподіл Стьюдента)
        ci_mu = stats.t.interval(gamma, df=df, loc=x_bar, scale=S / math.sqrt(n))
        width_mu = ci_mu[1] - ci_mu[0]
        
        # ДІ для дисперсії sigma^2 (хі-квадрат розподіл)
        chi2_upper = stats.chi2.ppf(1.0 - alpha / 2.0, df=df)
        chi2_lower = stats.chi2.ppf(alpha / 2.0, df=df)
        ci_var = ((df * S2) / chi2_upper, (df * S2) / chi2_lower)
        
        # ДІ для стандартного відхилення sigma
        ci_std = (math.sqrt(ci_var[0]), math.sqrt(ci_var[1]))
        
        print(f"\nНадійна ймовірність gamma = {gamma}:")
        print(f"  ДІ для mu:      [{ci_mu[0]:.2f}; {ci_mu[1]:.2f}] МБ (Ширина = {width_mu:.2f} МБ)")
        print(f"  ДІ для sigma^2: [{ci_var[0]:.2f}; {ci_var[1]:.2f}] МБ^2")
        print(f"  ДІ для sigma:   [{ci_std[0]:.2f}; {ci_std[1]:.2f}] МБ")
    print()

# =============================================================================
# БЛОК 3: Довірчий інтервал для ймовірності в схемі Бернуллі
# =============================================================================
def run_block_3():
    print("=== БЛОК 3: Довірчий інтервал для частки помилок (Бернуллі) ===")
    n = 500
    m = 35
    p_hat = m / n  # 0.07
    gamma = 0.95
    z = stats.norm.ppf(1.0 - (1.0 - gamma) / 2.0)  # ~1.96
    
    # 1. Наближений інтервал Волда
    margin_wald = z * math.sqrt((p_hat * (1.0 - p_hat)) / n)
    wald_low = p_hat - margin_wald
    wald_high = p_hat + margin_wald
    
    # 2. Точний інтервал Вілсона
    denom = 1.0 + (z**2) / n
    center = p_hat + (z**2) / (2.0 * n)
    half_width = z * math.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * n)) / n)
    wilson_low = (center - half_width) / denom
    wilson_high = (center + half_width) / denom
    
    print(f"Точкова оцінка частки помилок: p_hat = {p_hat:.4f} (n={n}, m={m})")
    print(f"Інтервал Волда (95%):   [{wald_low:.5f}; {wald_high:.5f}] (Ширина = {wald_high - wald_low:.5f})")
    print(f"Інтервал Вілсона (95%): [{wilson_low:.5f}; {wilson_high:.5f}] (Ширина = {wilson_high - wilson_low:.5f})")
    
    # 4. Мінімальний обсяг вибірки n для граничної похибки eps <= 0.01
    eps = 0.01
    n_min = math.ceil((z**2 * p_hat * (1.0 - p_hat)) / (eps**2))
    print(f"Мінімальний обсяг n для похибки eps <= {eps}: n >= {n_min}")
    
    # 3. Графік залежності ширини інтервалу Волда від n in [50, 5000]
    n_grid = np.linspace(50, 5000, 200)
    widths = 2.0 * z * np.sqrt((p_hat * (1.0 - p_hat)) / n_grid)
    
    plt.figure(figsize=(8, 5))
    plt.plot(n_grid, widths, color='purple', linewidth=2, label='Ширина ДІ Волда (gamma=0.95)')
    plt.axvline(n, color='orange', linestyle='--', label=f'Поточне n = {n}')
    plt.axvline(n_min, color='red', linestyle=':', label=f'Необхідне n = {n_min} (eps=0.01)')
    plt.title("Блок 3: Залежність ширини довірчого інтервалу від обсягу вибірки n")
    plt.xlabel("Обсяг вибірки n")
    plt.ylabel("Ширина інтервалу Delta")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.savefig("graphics/block3_wald_width.png", dpi=300)
    plt.close()
    print("-> Графік збережено в graphics/block3_wald_width.png\n")

# =============================================================================
# БЛОК 4: Варіант 8 (Час збірки проєкту)
# =============================================================================
def run_block_4():
    print("=== БЛОК 4: Варіант 8 (Час збірки проєкту) ===")
    n = 50
    x_bar = 4.2
    S = 0.8
    gamma = 0.95
    df = n - 1
    
    # 95% ДІ для середнього часу збірки (t-розподіл, бо дисперсія генеральна невідома)
    t_crit = stats.t.ppf(1.0 - (1.0 - gamma) / 2.0, df=df)
    eps_current = t_crit * (S / math.sqrt(n))
    ci_low = x_bar - eps_current
    ci_high = x_bar + eps_current
    width_current = ci_high - ci_low
    
    # Пошук n для вдвічі меншої ширини інтервалу (eps_new = eps_current / 2)
    # Оскільки ширина обернено пропорційна sqrt(n), для зменшення ширини у 2 рази n зростає в 4 рази
    eps_target = eps_current / 2.0
    z_crit = stats.norm.ppf(1.0 - (1.0 - gamma) / 2.0)
    n_required = math.ceil(((z_crit * S) / eps_target) ** 2)
    
    print(f"Поточні дані (n={n}): x_bar = {x_bar} хв, S = {S} хв")
    print(f"95% ДІ для середнього часу збірки: [{ci_low:.4f}; {ci_high:.4f}] хв")
    print(f"Поточна ширина інтервалу: {width_current:.4f} хв (похибка eps = {eps_current:.4f} хв)")
    print(f"Цільова ширина (удвічі менша): {width_current / 2.0:.4f} хв")
    print(f"Необхідна кількість вимірів n: {n_required} (збільшення приблизно у 4 рази)\n")


if __name__ == "__main__":
    run_block_1()
    run_block_2()
    run_block_3()
    run_block_4()