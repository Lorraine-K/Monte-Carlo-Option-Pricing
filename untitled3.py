import numpy as np

# Parameters
S0 = 100
K = 100
r = 0.05
sigma = 0.20
T = 1

def monte_carlo_option(M, option='call', seed=123):
    np.random.seed(seed)

    Z = np.random.randn(M)

    ST = S0 * np.exp((r - 0.5 * sigma**2) * T
                     + sigma * np.sqrt(T) * Z)

    if option == 'call':
        payoff = np.maximum(ST - K, 0)
    else:
        payoff = np.maximum(K - ST, 0)

    price = np.exp(-r*T) * np.mean(payoff)

    variance = np.var(payoff, ddof=1)
    se = np.exp(-r*T) * np.sqrt(variance / M)

    return price, se

Ms = [10**3, 10**4, 10**5, 10**6]

print("European Call")
print("-----------------------------")
for M in Ms:
    price, se = monte_carlo_option(M, 'call')
    print(f"M={M:<8} Price={price:.6f}   SE={se:.6f}")

print("\nEuropean Put")
print("-----------------------------")
for M in Ms:
    price, se = monte_carlo_option(M, 'put')
    print(f"M={M:<8} Price={price:.6f}   SE={se:.6f}")

print("\nPut-Call Parity")
print("-----------------------------")
parity = S0 - K*np.exp(-r*T)

for M in Ms:
    call, se_call = monte_carlo_option(M, 'call')
    put, se_put = monte_carlo_option(M, 'put')

    lhs = abs(call - put - parity)

    print(f"M={M:<8} |Difference|={lhs:.6f}, 2SE={2*max(se_call,se_put):.6f}")

import numpy as np
import matplotlib.pyplot as plt

def price_european_options(S0, K, r, sigma, T, M):
    """
    Price European call and put options using Monte Carlo simulation.

    Parameters:
    S0: Initial stock price
    K: Strike price
    r: Risk-free rate
    sigma: Volatility
    T: Time to maturity
    M: Number of simulations

    Returns:
    call_price: Estimated call price
    call_se: Standard error of call price
    put_price: Estimated put price
    put_se: Standard error of put price
    """
    # Generate random normal variables
    Z = np.random.normal(0, 1, M)

    # Simulate terminal stock prices using exact GBM
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    # Calculate payoffs
    call_payoffs = np.maximum(ST - K, 0)
    put_payoffs = np.maximum(K - ST, 0)

    # Discount to present value
    discount_factor = np.exp(-r * T)

    # Call price and standard error
    call_mean = np.mean(call_payoffs)
    call_var = np.var(call_payoffs, ddof=1)  # Sample variance
    call_price = discount_factor * call_mean
    call_se = discount_factor * np.sqrt(call_var / M)

    # Put price and standard error
    put_mean = np.mean(put_payoffs)
    put_var = np.var(put_payoffs, ddof=1)
    put_price = discount_factor * put_mean
    put_se = discount_factor * np.sqrt(put_var / M)

    return call_price, call_se, put_price, put_se

# Parameters
S0 = 100
K = 100
r = 0.05
sigma = 0.2
T = 1

# Different sample sizes
M_values = [10**3, 10**4, 10**5, 10**6]

# Set seed for reproducibility
np.random.seed(42)

print("=" * 80)
print(f"{'M':<12} {'Call Price':<15} {'Call SE':<15} {'Put Price':<15} {'Put SE':<15} {'Put-Call Parity Check'}")
print("-" * 80)

# Store results for convergence analysis
results = []

for M in M_values:
    call_price, call_se, put_price, put_se = price_european_options(S0, K, r, sigma, T, M)

    # Put-call parity: C - P = S0 - K*e^(-rT)
    theoretical_diff = S0 - K * np.exp(-r * T)
    mc_diff = call_price - put_price
    diff_error = np.abs(mc_diff - theoretical_diff)
    se_combined = 2 * np.sqrt(call_se**2 + put_se**2)  # Combined standard error

    parity_check = "✓ PASS" if diff_error < 2 * se_combined else "✗ FAIL"

    print(f"{M:<12} {call_price:<15.6f} {call_se:<15.6f} {put_price:<15.6f} {put_se:<15.6f} {parity_check}")

    results.append({
        'M': M,
        'call_price': call_price,
        'call_se': call_se,
        'put_price': put_price,
        'put_se': put_se,
        'diff_error': diff_error
    })

print("=" * 80)
print("\nTheoretical put-call parity value: S0 - K*e^(-rT) =", S0 - K * np.exp(-r * T))

# Convergence analysis
print("\n" + "=" * 80)
print("Convergence Analysis:")
print("-" * 80)
print(f"{'M':<12} {'Call SE':<15} {'Put SE':<15} {'SE ratio (M/M_prev)':<20}")
print("-" * 80)

prev_M = None
for res in results:
    if prev_M is not None:
        ratio_call = res['call_se'] / prev_M['call_se']
        ratio_put = res['put_se'] / prev_M['put_se']
        print(f"{res['M']:<12} {res['call_se']:<15.6f} {res['put_se']:<15.6f} {ratio_call:.4f} (call), {ratio_put:.4f} (put)")
    else:
        print(f"{res['M']:<12} {res['call_se']:<15.6f} {res['put_se']:<15.6f} {'N/A':<20}")
    prev_M = res

print("=" * 80)

# Convergence rate plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

M_values_log = np.log10(M_values)

# Plot standard errors
ax1.loglog(M_values, [r['call_se'] for r in results], 'o-', label='Call SE', linewidth=2, markersize=8)
ax1.loglog(M_values, [r['put_se'] for r in results], 's-', label='Put SE', linewidth=2, markersize=8)
ax1.loglog(M_values, [1/np.sqrt(M) for M in M_values], '--', label='O(1/√M) reference', alpha=0.7, color='gray')
ax1.set_xlabel('Number of simulations (M)', fontsize=12)
ax1.set_ylabel('Standard Error', fontsize=12)
ax1.set_title('Convergence Rate of Monte Carlo Estimator', fontsize=14)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot errors relative to theoretical
theoretical_call = 10.4506  # Black-Scholes call price (approx)
theoretical_put = 7.0740    # Black-Scholes put price (approx)

ax2.semilogx(M_values, [abs(r['call_price'] - theoretical_call) for r in results], 'o-',
             label='Call absolute error', linewidth=2, markersize=8)
ax2.semilogx(M_values, [abs(r['put_price'] - theoretical_put) for r in results], 's-',
             label='Put absolute error', linewidth=2, markersize=8)
ax2.semilogx(M_values, [1/np.sqrt(M) for M in M_values], '--', label='O(1/√M) reference', alpha=0.7, color='gray')
ax2.set_xlabel('Number of simulations (M)', fontsize=12)
ax2.set_ylabel('Absolute Error', fontsize=12)
ax2.set_title('Error vs. Black-Scholes Price', fontsize=14)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('convergence_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional convergence analysis
print("\nDetailed Convergence Analysis:")
print("-" * 80)

# Calculate convergence rate
for i in range(len(results)-1):
    M_prev = results[i]['M']
    M_curr = results[i+1]['M']
    factor = np.sqrt(M_curr / M_prev)  # Expected reduction factor

    print(f"From M={M_prev} to M={M_curr}:")
    print(f"  Expected SE reduction factor: 1/{factor:.2f} = {1/factor:.4f}")
    print(f"  Actual call SE reduction factor: {results[i]['call_se']/results[i+1]['call_se']:.4f}")
    print(f"  Actual put SE reduction factor: {results[i]['put_se']/results[i+1]['put_se']:.4f}")
    print()

print("=" * 80)

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from mpl_toolkits.mplot3d import Axes3D

def price_european_euler(S0, K, r, sigma, T, M, m):
    """
    Price European call option using Euler scheme with M paths and m time steps.

    Parameters:
    S0: Initial stock price
    K: Strike price
    r: Risk-free rate
    sigma: Volatility
    T: Time to maturity
    M: Number of simulations
    m: Number of time steps

    Returns:
    call_price: Estimated call price
    call_se: Standard error of call price
    """
    dt = T / m

    # Generate random normal variables for all paths and time steps
    Z = np.random.normal(0, 1, (M, m))

    # Initialize stock price matrix
    S = np.zeros((M, m + 1))
    S[:, 0] = S0

    # Euler scheme simulation
    for t in range(m):
        S[:, t + 1] = S[:, t] * (1 + r * dt + sigma * np.sqrt(dt) * Z[:, t])

    # Terminal prices
    ST = S[:, -1]

    # Call payoffs
    call_payoffs = np.maximum(ST - K, 0)

    # Discount to present value
    discount_factor = np.exp(-r * T)
    call_price = discount_factor * np.mean(call_payoffs)
    call_se = discount_factor * np.std(call_payoffs, ddof=1) / np.sqrt(M)

    return call_price, call_se

# Parameters
S0 = 100
K = 100
r = 0.05
sigma = 0.2
T = 1

# Black-Scholes call price (analytical)
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
VBS = S0 * (1 - np.exp(-r*T) * np.exp(d1**2/2) / np.sqrt(2*np.pi) * (d1 + 1/d1))  # Simplified
# Let's use scipy for accurate BS price
from scipy.stats import norm
VBS = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

print("=" * 100)
print(f"Black-Scholes Call Price: {VBS:.6f}")
print("=" * 100)

# ============================================================================
# Part 1: Fix m=100, vary M to verify SE ∝ 1/√M
# ============================================================================
print("\n" + "=" * 100)
print("PART 1: Verification of SE ∝ 1/√M (m=100 fixed)")
print("=" * 100)

M_values_part1 = [10**2, 10**3, 10**4, 10**5]
m_fixed = 100

results_part1 = []
np.random.seed(42)

print(f"{'M':<12} {'Call Price':<18} {'SE':<15} {'SE * √M':<15}")
print("-" * 100)

for M in M_values_part1:
    price, se = price_european_euler(S0, K, r, sigma, T, M, m_fixed)
    se_sqrtM = se * np.sqrt(M)
    results_part1.append({'M': M, 'price': price, 'se': se, 'se_sqrtM': se_sqrtM})
    print(f"{M:<12} {price:<18.6f} {se:<15.6f} {se_sqrtM:<15.6f}")

# Check if SE*√M is approximately constant
se_sqrtM_values = [r['se_sqrtM'] for r in results_part1]
mean_se_sqrtM = np.mean(se_sqrtM_values)
std_se_sqrtM = np.std(se_sqrtM_values)
print("-" * 100)
print(f"Mean(SE * √M): {mean_se_sqrtM:.6f}")
print(f"Std(SE * √M):  {std_se_sqrtM:.6f}")
print(f"Relative variation: {std_se_sqrtM/mean_se_sqrtM*100:.2f}%")
print("✓ SE ∝ 1/√M verified" if std_se_sqrtM/mean_se_sqrtM < 0.10 else "✗ Not well verified")

# ============================================================================
# Part 2: Fix M=10^5, vary m to check for systematic bias
# ============================================================================
print("\n" + "=" * 100)
print("PART 2: Systematic Bias Analysis (M=10^5 fixed)")
print("=" * 100)

M_fixed_part2 = 10**5
m_values_part2 = [10, 50, 100, 500, 1000]

results_part2 = []
np.random.seed(42)

print(f"{'m':<10} {'Call Price':<18} {'SE':<15} {'Error':<15} {'Bias':<15}")
print("-" * 100)

for m in m_values_part2:
    price, se = price_european_euler(S0, K, r, sigma, T, M_fixed_part2, m)
    error = price - VBS
    results_part2.append({'m': m, 'price': price, 'se': se, 'error': error})
    print(f"{m:<10} {price:<18.6f} {se:<15.6f} {error:<15.6f} {'N/A' if m==10 else '':<15}")

# Check for systematic bias
print("-" * 100)
errors = [r['error'] for r in results_part2]
print(f"Error range: {min(errors):.6f} to {max(errors):.6f}")
print(f"Error std dev: {np.std(errors):.6f}")
print(f"Max |error|: {max(abs(np.array(errors))):.6f}")

# Check if error decreases with m (indicates discretization bias)
if len(errors) > 1:
    # Fit line to see trend
    from scipy.stats import linregress
    slope, intercept, r_value, p_value, std_err = linregress(np.log(m_values_part2), errors)
    print(f"\nLog-log regression: error ∝ m^{slope:.3f}")
    if slope < -0.5:
        print("✓ Systematic bias decreasing with m (converging to BS)")
    else:
        print("⚠ No strong systematic bias detected")

# ============================================================================
# Part 3: Convergence table showing error as function of M and m
# ============================================================================
print("\n" + "=" * 100)
print("PART 3: Convergence Table - Error |V̂M - VBS|")
print("=" * 100)

M_values_part3 = [10**2, 10**3, 10**4, 10**5]
m_values_part3 = [10, 50, 100, 500, 1000]

# Create error matrix
error_matrix = np.zeros((len(M_values_part3), len(m_values_part3)))
se_matrix = np.zeros((len(M_values_part3), len(m_values_part3)))

np.random.seed(42)

print(f"{'M\\m':<10}", end="")
for m in m_values_part3:
    print(f"{m:<12}", end="")
print()
print("-" * 100)

for i, M in enumerate(M_values_part3):
    print(f"{M:<10}", end="")
    for j, m in enumerate(m_values_part3):
        price, se = price_european_euler(S0, K, r, sigma, T, M, m)
        error = abs(price - VBS)
        error_matrix[i, j] = error
        se_matrix[i, j] = se
        print(f"{error:<12.6f}", end="")
    print()

# Heatmap visualization
fig = plt.figure(figsize=(14, 6))

# Subplot 1: Error heatmap
ax1 = plt.subplot(121)
im = ax1.imshow(error_matrix, cmap='YlOrRd', aspect='auto',
                extent=[min(m_values_part3), max(m_values_part3),
                        min(M_values_part3), max(M_values_part3)],
                origin='lower', norm='log')
ax1.set_xlabel('Number of time steps (m)', fontsize=12)
ax1.set_ylabel('Number of simulations (M)', fontsize=12)
ax1.set_title('Error |V̂M - VBS| (log scale)', fontsize=14)
ax1.set_xscale('log')
ax1.set_yscale('log')
plt.colorbar(im, ax=ax1, label='Absolute Error')

# Subplot 2: 3D surface
ax2 = plt.subplot(122, projection='3d')
M_grid, m_grid = np.meshgrid(m_values_part3, M_values_part3)
surf = ax2.plot_surface(m_grid, M_grid, error_matrix, cmap='viridis', alpha=0.8)
ax2.set_xlabel('m (time steps)', fontsize=10)
ax2.set_ylabel('M (simulations)', fontsize=10)
ax2.set_zlabel('Error', fontsize=10)
ax2.set_title('Convergence Surface', fontsize=14)
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.view_init(elev=25, azim=-45)

plt.tight_layout()
plt.savefig('convergence_surface.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# Part 4: Optimal (M*, m*) allocation for budget C = 10^7 operations
# ============================================================================
print("\n" + "=" * 100)
print("PART 4: Optimal Allocation for Budget C = 10^7 Operations")
print("=" * 100)

# Each operation: one Euler step per path
# Cost = M * m
C = 10**7

# Analyze error components
# Total error ≈ sqrt(Variance/M + Bias(m)^2)
# Bias(m) ≈ C_bias / m (first-order discretization)

# Estimate bias coefficient from existing data
m_values_for_bias = [10, 50, 100, 500, 1000]
errors_for_bias = [abs(r['error']) for r in results_part2]

# Fit bias ≈ C_bias / m
from scipy.optimize import curve_fit

def bias_model(m, C_bias):
    return C_bias / m

popt, pcov = curve_fit(bias_model, m_values_for_bias, errors_for_bias)
C_bias = popt[0]
print(f"Estimated bias coefficient C_bias: {C_bias:.6f}")

# Estimate variance from part 1
variance = mean_se_sqrtM**2
print(f"Estimated variance per path: {variance:.6f}")

# For a given budget C = M*m, find optimal allocation
def total_error(m, C_bias, variance, C):
    M = C / m
    if M < 1:
        return np.inf
    # Total error = sqrt(variance/M + (C_bias/m)^2)
    return np.sqrt(variance/M + (C_bias/m)**2)

# Search for optimal m
m_range = np.logspace(0.5, 3.5, 1000)
errors_total = [total_error(m, C_bias, variance, C) for m in m_range]

optimal_idx = np.argmin(errors_total)
m_optimal = m_range[optimal_idx]
M_optimal = C / m_optimal

print(f"\nOptimal allocation for C={C:.0e}:")
print(f"  m* = {m_optimal:.0f} time steps")
print(f"  M* = {M_optimal:.0f} simulations")
print(f"  Total cost = {m_optimal * M_optimal:.0f} operations")
print(f"  Minimum total error: {errors_total[optimal_idx]:.6f}")

# Error components at optimum
variance_term = variance / M_optimal
bias_term = (C_bias / m_optimal)**2
print(f"\nError components at optimum:")
print(f"  Variance error: {np.sqrt(variance_term):.6f}")
print(f"  Bias error: {np.sqrt(bias_term):.6f}")

# Plot error vs m for fixed budget
fig, ax = plt.subplots(figsize=(10, 6))
ax.loglog(m_range, errors_total, 'b-', linewidth=2, label='Total Error')
ax.axvline(m_optimal, color='r', linestyle='--', alpha=0.7,
           label=f'm* = {m_optimal:.0f}')
ax.axhline(errors_total[optimal_idx], color='g', linestyle='--', alpha=0.7,
           label=f'Minimum error = {errors_total[optimal_idx]:.6f}')

# Plot individual error components
variance_errors = [np.sqrt(variance/(C/m)) for m in m_range]
bias_errors = [C_bias/m for m in m_range]
ax.loglog(m_range, variance_errors, 'g--', alpha=0.5, label='Variance component')
ax.loglog(m_range, bias_errors, 'r--', alpha=0.5, label='Bias component')

ax.set_xlabel('Number of time steps (m)', fontsize=12)
ax.set_ylabel('Total Error', fontsize=12)
ax.set_title(f'Error vs m for fixed budget C={C:.0e}', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('optimal_allocation.png', dpi=300, bbox_inches='tight')
plt.show()

# Summary table for different allocations near optimum
print("\n" + "=" * 100)
print("Comparison of allocations near optimum:")
print("-" * 100)
print(f"{'m':<10} {'M':<15} {'Cost':<15} {'Error':<15} {'Error relative to optimum':<15}")
print("-" * 100)

test_m_values = [int(m_optimal * f) for f in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]]
for m in test_m_values:
    if m > 0:
        M = C / m
        error = total_error(m, C_bias, variance, C)
        relative_error = error / errors_total[optimal_idx]
        print(f"{m:<10} {M:<15.0f} {C:<15.0f} {error:<15.6f} {relative_error:<15.4f}")

print("=" * 100)

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def price_digital_call_analytical(S0, K, r, sigma, T):
    """
    Analytical Black-Scholes price for digital call option.
    Digital call pays 1 if ST > K, else 0.
    """
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    price = np.exp(-r*T) * norm.cdf(d2)
    return price

def price_digital_call_mc(S0, K, r, sigma, T, M):
    """
    Price digital call using plain Monte Carlo with exact GBM simulation.
    """
    Z = np.random.normal(0, 1, M)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    # Digital call payoff: 1 if ST > K, else 0
    payoffs = np.where(ST > K, 1.0, 0.0)

    discount_factor = np.exp(-r * T)
    price = discount_factor * np.mean(payoffs)
    se = discount_factor * np.std(payoffs, ddof=1) / np.sqrt(M)

    return price, se

def price_vanilla_call_mc(S0, K, r, sigma, T, M):
    """
    Price vanilla call using plain Monte Carlo with exact GBM simulation.
    """
    Z = np.random.normal(0, 1, M)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    payoffs = np.maximum(ST - K, 0)

    discount_factor = np.exp(-r * T)
    price = discount_factor * np.mean(payoffs)
    se = discount_factor * np.std(payoffs, ddof=1) / np.sqrt(M)

    return price, se

# Parameters
S0 = 5
K = 5
r = 0.06
sigma = 0.3
T = 1

# Analytical price
Vdig_analytical = price_digital_call_analytical(S0, K, r, sigma, T)
print("=" * 100)
print(f"Digital Call Option Pricing")
print("=" * 100)
print(f"Parameters: S0={S0}, K={K}, r={r}, sigma={sigma}, T={T}")
print(f"Analytical BS price (digital): {Vdig_analytical:.6f}")

# Also compute vanilla call for comparison
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
Vvanilla_analytical = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
print(f"Analytical BS price (vanilla call): {Vvanilla_analytical:.6f}")
print("=" * 100)

# Part 2: Price digital call for different M
M_values = [10**3, 10**4, 10**5, 10**6]

print("\n" + "=" * 100)
print("PART 2: Digital Call Pricing with Plain MC")
print("=" * 100)
print(f"{'M':<12} {'Digital Price':<18} {'SE':<15} {'Error':<15}")
print("-" * 100)

digital_results = []
np.random.seed(42)

for M in M_values:
    price, se = price_digital_call_mc(S0, K, r, sigma, T, M)
    error = abs(price - Vdig_analytical)
    digital_results.append({'M': M, 'price': price, 'se': se, 'error': error})
    print(f"{M:<12} {price:<18.6f} {se:<15.6f} {error:<15.6f}")

print("=" * 100)

# Part 3: Compare with vanilla call convergence
print("\n" + "=" * 100)
print("PART 3: Convergence Comparison - Digital vs Vanilla Call")
print("=" * 100)

np.random.seed(42)
vanilla_results = []

print(f"{'M':<12} {'Digital SE':<15} {'Vanilla SE':<15} {'SE Ratio (Digital/Vanilla)':<30}")
print("-" * 100)

for M in M_values:
    digital_price, digital_se = price_digital_call_mc(S0, K, r, sigma, T, M)
    vanilla_price, vanilla_se = price_vanilla_call_mc(S0, K, r, sigma, T, M)
    vanilla_results.append({'M': M, 'price': vanilla_price, 'se': vanilla_se})

    ratio = digital_se / vanilla_se
    print(f"{M:<12} {digital_se:<15.6f} {vanilla_se:<15.6f} {ratio:<30.4f}")

print("=" * 100)

# Analyze why digital has larger SE
print("\n" + "=" * 100)
print("Analysis: Why Digital Call has Larger Standard Error")
print("=" * 100)

# Theoretical variance for digital option
p = norm.cdf(d2)  # Probability of being in-the-money
digital_variance_theoretical = p * (1 - p) * np.exp(-2*r*T)
digital_se_theoretical = np.sqrt(digital_variance_theoretical / M_values[-1])

# Theoretical variance for vanilla call (approximate)
# For vanilla call, payoff has smoother behavior
vanilla_variance_theoretical = np.var(np.maximum(
    S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*np.random.normal(0,1,1000000)) - K, 0
)) * np.exp(-2*r*T)
vanilla_se_theoretical = np.sqrt(vanilla_variance_theoretical / M_values[-1])

print(f"Digital call SE (M={M_values[-1]}): {digital_se:.6f}")
print(f"Vanilla call SE (M={M_values[-1]}): {vanilla_se:.6f}")
print(f"\nTheoretical explanation:")
print(f"  - Digital payoff is discontinuous (binary: 0 or 1)")
print(f"  - Vanilla payoff is continuous (max(ST-K, 0))")
print(f"  - Discontinuous payoffs have higher variance for the same M")
print(f"  - SE ratio ≈ {digital_se/vanilla_se:.2f} for M={M_values[-1]}")
print(f"  - Digital SE ∝ sqrt(p(1-p)/M) where p = P(ST > K)")
print(f"  - p = P(ST > K) = {p:.4f}")
print(f"  - Maximum variance occurs when p=0.5 (ATM options)")

# Part 4: Plot convergence curves with 95% confidence bands
print("\n" + "=" * 100)
print("PART 4: Convergence Curves with 95% Confidence Bands")
print("=" * 100)

# Generate convergence paths for plotting
np.random.seed(123)
M_plot = np.logspace(1, 6, 100, dtype=int)

# Store running estimates and SEs
digital_prices = []
digital_ses = []
vanilla_prices = []
vanilla_ses = []

# Use a larger initial simulation to build path
M_total = 10**6
Z = np.random.normal(0, 1, M_total)
ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

digital_payoffs = np.where(ST > K, 1.0, 0.0)
vanilla_payoffs = np.maximum(ST - K, 0)

discount_factor = np.exp(-r * T)

# Compute cumulative estimates
for M in M_plot:
    M_int = int(M)
    # Digital
    digital_mean = np.mean(digital_payoffs[:M_int])
    digital_var = np.var(digital_payoffs[:M_int], ddof=1) if M_int > 1 else 0
    digital_prices.append(discount_factor * digital_mean)
    digital_ses.append(discount_factor * np.sqrt(digital_var / M_int))

    # Vanilla
    vanilla_mean = np.mean(vanilla_payoffs[:M_int])
    vanilla_var = np.var(vanilla_payoffs[:M_int], ddof=1) if M_int > 1 else 0
    vanilla_prices.append(discount_factor * vanilla_mean)
    vanilla_ses.append(discount_factor * np.sqrt(vanilla_var / M_int))

# Convert to numpy arrays
M_plot = np.array(M_plot)
digital_prices = np.array(digital_prices)
digital_ses = np.array(digital_ses)
vanilla_prices = np.array(vanilla_prices)
vanilla_ses = np.array(vanilla_ses)

# Create the plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Digital Call convergence
ax1.plot(M_plot, digital_prices, 'b-', linewidth=2, label='MC estimate')
ax1.axhline(Vdig_analytical, color='r', linestyle='--', linewidth=2, label='Analytical BS')
# 95% confidence bands
ax1.fill_between(M_plot, digital_prices - 1.96*digital_ses,
                 digital_prices + 1.96*digital_ses,
                 alpha=0.3, color='blue', label='95% CI')
ax1.set_xscale('log')
ax1.set_xlabel('Number of simulations (M)', fontsize=12)
ax1.set_ylabel('Digital Call Price', fontsize=12)
ax1.set_title('Digital Call Convergence', fontsize=14)
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

# Plot 2: Comparison of both options
ax2.plot(M_plot, digital_prices, 'b-', linewidth=2, label='Digital call')
ax2.fill_between(M_plot, digital_prices - 1.96*digital_ses,
                 digital_prices + 1.96*digital_ses,
                 alpha=0.2, color='blue')
ax2.plot(M_plot, vanilla_prices, 'g-', linewidth=2, label='Vanilla call')
ax2.fill_between(M_plot, vanilla_prices - 1.96*vanilla_ses,
                 vanilla_prices + 1.96*vanilla_ses,
                 alpha=0.2, color='green')
# Analytical values
ax2.axhline(Vdig_analytical, color='b', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.axhline(Vvanilla_analytical, color='g', linestyle='--', linewidth=1.5, alpha=0.7)

ax2.set_xscale('log')
ax2.set_xlabel('Number of simulations (M)', fontsize=12)
ax2.set_ylabel('Option Price', fontsize=12)
ax2.set_title('Convergence Comparison: Digital vs Vanilla Call', fontsize=14)
ax2.legend(loc='best')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('digital_vs_vanilla_convergence.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional analysis: SE vs M on log-log scale
fig, ax = plt.subplots(figsize=(10, 6))

# Theoretical SE scaling
M_theory = np.array([10**2, 10**3, 10**4, 10**5, 10**6])
digital_se_theory = np.sqrt(p*(1-p)*np.exp(-2*r*T) / M_theory)
vanilla_se_theory = np.sqrt(vanilla_variance_theoretical / M_theory)

# Plot actual SEs from our simulation
ax.loglog(M_values, [r['se'] for r in digital_results], 'bo-',
          linewidth=2, markersize=8, label='Digital (MC)')
ax.loglog(M_values, [r['se'] for r in vanilla_results], 'go-',
          linewidth=2, markersize=8, label='Vanilla (MC)')

# Plot theoretical SEs
ax.loglog(M_theory, digital_se_theory, 'b--', alpha=0.5,
          label=f'Digital (theoretical: p={p:.3f})')
ax.loglog(M_theory, vanilla_se_theory, 'g--', alpha=0.5,
          label='Vanilla (theoretical)')

# Add reference slope
M_ref = np.array([10**2, 10**6])
SE_ref = digital_se_theory[0] * np.sqrt(M_theory[0]/M_ref)
ax.loglog(M_ref, SE_ref, 'k--', alpha=0.3, label='O(1/√M)')

ax.set_xlabel('Number of simulations (M)', fontsize=12)
ax.set_ylabel('Standard Error (SE)', fontsize=12)
ax.set_title('SE Comparison: Digital vs Vanilla Call', fontsize=14)
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('se_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Summary statistics
print("\n" + "=" * 100)
print("Summary Statistics for M=10^6")
print("=" * 100)
print(f"{'Metric':<30} {'Digital Call':<20} {'Vanilla Call':<20}")
print("-" * 100)
print(f"{'Price':<30} {digital_prices[-1]:<20.6f} {vanilla_prices[-1]:<20.6f}")
print(f"{'Analytical Price':<30} {Vdig_analytical:<20.6f} {Vvanilla_analytical:<20.6f}")
print(f"{'Standard Error':<30} {digital_ses[-1]:<20.6f} {vanilla_ses[-1]:<20.6f}")
print(f"{'SE Ratio (Digital/Vanilla)':<30} {digital_ses[-1]/vanilla_ses[-1]:<20.4f}")
print(f"{'95% CI Width':<30} {1.96*digital_ses[-1]:<20.6f} {1.96*vanilla_ses[-1]:<20.6f}")
print(f"{'Relative Error (SE/Price)':<30} {digital_ses[-1]/Vdig_analytical:<20.4f} {vanilla_ses[-1]/Vvanilla_analytical:<20.4f}")
print("=" * 100)
