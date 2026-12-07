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

if __name__ == "__main__":
    run_block_1()