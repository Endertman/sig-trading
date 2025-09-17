"""
Exogenous Signal Trading Example

This example demonstrates trading under an exogenous signal using the Signature Trading framework.
The setup follows the paper's example where an asset process is driven by a latent process
that depends on an observable signal through a kernel.

Key Features:
- Mean-reverting signal process
- Path-dependent impact on asset returns
- Comparison with classical factor models
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
from ..sig_factor_model import SigFactorModel
from ..portfolio_optimization import SignaturePortfolioOptimizer


def simulate_signal_process(n_steps: int = 1000, kappa: float = 0.1,
                          sigma_f: float = 0.2) -> np.ndarray:
    """
    Simulate a mean-reverting signal process.

    Args:
        n_steps: Number of time steps
        kappa: Mean-reversion speed
        sigma_f: Signal volatility

    Returns:
        Signal path of shape (n_steps,)
    """
    dt = 1.0 / n_steps
    f = np.zeros(n_steps)
    f[0] = 0.0  # Start at zero

    for t in range(1, n_steps):
        df = -kappa * f[t-1] * dt + sigma_f * np.sqrt(dt) * np.random.normal()
        f[t] = f[t-1] + df

    return f


def simulate_latent_process(signal: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Simulate the latent process that impacts asset returns.

    Args:
        signal: Signal path
        alpha: Decay parameter for the kernel

    Returns:
        Latent process path
    """
    n_steps = len(signal)
    dt = 1.0 / n_steps
    Z = np.zeros(n_steps)

    # Simple exponential kernel integration
    for t in range(1, n_steps):
        kernel_sum = 0
        for s in range(t):
            kernel_sum += np.exp(-alpha * (t - s) * dt) * (signal[s+1] - signal[s])
        Z[t] = kernel_sum * dt

    return Z


def simulate_asset_process(latent_process: np.ndarray, sigma_x: float = 0.3) -> np.ndarray:
    """
    Simulate asset price process driven by latent process.

    Args:
        latent_process: Latent driving process
        sigma_x: Asset volatility

    Returns:
        Asset price path
    """
    n_steps = len(latent_process)
    dt = 1.0 / n_steps
    X = np.zeros(n_steps)
    X[0] = 1.0  # Start at 1

    for t in range(1, n_steps):
        dX = latent_process[t] * dt + sigma_x * np.sqrt(dt) * np.random.normal()
        X[t] = X[t-1] * np.exp(dX)  # Log-normal dynamics

    return X


def generate_sample_paths(n_paths: int = 100, n_steps: int = 1000) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Generate sample paths for signals and assets.

    Args:
        n_paths: Number of sample paths
        n_steps: Steps per path

    Returns:
        Tuple of (asset_paths, signal_paths)
    """
    asset_paths = []
    signal_paths = []

    for _ in range(n_paths):
        # Simulate signal
        signal = simulate_signal_process(n_steps)

        # Simulate latent process
        latent = simulate_latent_process(signal)

        # Simulate asset
        asset = simulate_asset_process(latent)

        # Store as arrays
        asset_paths.append(asset.reshape(-1, 1))  # Single asset
        signal_paths.append(signal.reshape(-1, 1))

    return asset_paths, signal_paths


def classical_factor_model(signal_paths: List[np.ndarray], asset_paths: List[np.ndarray]) -> dict:
    """
    Implement classical factor model for comparison.

    Args:
        signal_paths: List of signal paths
        asset_paths: List of asset paths

    Returns:
        Model results dictionary
    """
    # Simple linear regression: returns ~ signal
    returns = []
    signals = []

    for asset_path, signal_path in zip(asset_paths, signal_paths):
        asset_returns = np.diff(np.log(asset_path.flatten()))
        signal_values = signal_path.flatten()[:-1]  # Align with returns

        returns.extend(asset_returns)
        signals.extend(signal_values)

    # Fit linear model
    X = np.column_stack([np.ones(len(signals)), signals])
    y = np.array(returns)

    # OLS solution
    beta = np.linalg.inv(X.T @ X) @ X.T @ y

    # Predict returns
    predicted_returns = X @ beta

    # Compute metrics
    mse = np.mean((y - predicted_returns) ** 2)
    r_squared = 1 - np.sum((y - predicted_returns) ** 2) / np.sum((y - np.mean(y)) ** 2)

    return {
        'beta': beta,
        'mse': mse,
        'r_squared': r_squared,
        'predicted_returns': predicted_returns
    }


def run_exogenous_signal_example():
    """
    Run the complete exogenous signal trading example.
    """
    print("Running Exogenous Signal Trading Example")
    print("=" * 50)

    # Generate sample data
    print("Generating sample paths...")
    asset_paths, signal_paths = generate_sample_paths(n_paths=50, n_steps=500)

    # Initialize Sig-Factor Model
    model = SigFactorModel(n_assets=1, n_factors=1, signature_depth=2)

    # Construct market factor processes
    market_processes = model.construct_market_factor_process(asset_paths, signal_paths)

    # Fit expected signatures
    print("Fitting expected signatures...")
    model.fit_expected_signatures(market_processes)

    # Compute signature PnL attribution
    mu_sig, sigma_sig = model.compute_signature_pnl_attribution()

    # Optimize portfolio
    optimizer = SignaturePortfolioOptimizer(mu_sig, sigma_sig, n_assets=1)
    max_variance = 0.01  # 1% max variance
    optimal_coeffs = optimizer.compute_optimal_strategy(max_variance)

    # Create trading strategy
    strategy = model.create_signature_trading_strategy(optimal_coeffs)

    # Compare with classical factor model
    classical_results = classical_factor_model(signal_paths, asset_paths)

    print("\nResults:")
    print(f"Classical Factor Model R²: {classical_results['r_squared']:.4f}")
    print(f"Signature Strategy Coefficients: {optimal_coeffs[:5]}...")  # Show first 5

    # Plot comparison
    plt.figure(figsize=(12, 8))

    # Plot sample signal and asset paths
    plt.subplot(2, 2, 1)
    plt.plot(signal_paths[0], label='Signal')
    plt.plot(asset_paths[0], label='Asset')
    plt.title('Sample Signal and Asset Paths')
    plt.legend()

    # Plot efficient frontier
    variance_levels = np.linspace(0.001, 0.05, 20)
    returns, variances = optimizer.compute_efficient_frontier(variance_levels)

    plt.subplot(2, 2, 2)
    plt.plot(variances, returns, 'b-', label='Signature Efficient Frontier')
    plt.scatter(variances, returns, c='red', s=30)
    plt.xlabel('Variance')
    plt.ylabel('Expected Return')
    plt.title('Signature Efficient Frontier')
    plt.grid(True)

    # Plot strategy performance
    plt.subplot(2, 2, 3)
    # Simulate strategy performance on test data
    test_asset, test_signal = generate_sample_paths(n_paths=1, n_steps=500)
    test_market = model.construct_market_factor_process(test_asset, test_signal)[0]

    positions = []
    pnls = []
    current_path = test_market[:10]  # Start with first 10 observations

    for t in range(10, len(test_market)):
        # Update path
        current_path = test_market[:t+1]

        # Get position
        position = strategy.compute_position(current_path[:, 1:])  # Asset part only
        positions.append(position[0])

        # Compute PnL for next step
        if t < len(test_market) - 1:
            asset_return = (test_market[t+1, 1] - test_market[t, 1]) / test_market[t, 1]
            pnl = position[0] * asset_return
            pnls.append(pnl)

    plt.plot(pnls, label='Strategy PnL')
    plt.title('Strategy Performance on Test Data')
    plt.xlabel('Time')
    plt.ylabel('PnL')

    plt.tight_layout()
    plt.show()

    print("\nExample completed successfully!")


if __name__ == "__main__":
    run_exogenous_signal_example()