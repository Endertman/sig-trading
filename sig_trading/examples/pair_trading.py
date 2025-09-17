"""
Pair Trading Example

This example demonstrates pair trading using the Signature Trading framework.
Pair trading exploits mean-reverting relationships between two assets, where
the spread between their prices tends to converge.

Key Features:
- Mean-reverting spread dynamics
- Signature-based spread trading
- Comparison with classical pairs trading
- Path-dependent volatility capture
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
from ..sig_factor_model import SigFactorModel
from ..portfolio_optimization import SignaturePortfolioOptimizer


def simulate_cointegrated_pair(n_steps: int = 1000, mu: float = 0.0, kappa: float = 0.5,
                             sigma: float = 0.1, correlation: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate a cointegrated asset pair with mean-reverting spread.

    Args:
        n_steps: Number of time steps
        mu: Long-term mean of spread
        kappa: Mean-reversion speed
        sigma: Volatility of spread
        correlation: Correlation between assets

    Returns:
        Tuple of (asset1_prices, asset2_prices)
    """
    dt = 1.0 / n_steps

    # Initialize prices
    X1 = np.zeros(n_steps)
    X2 = np.zeros(n_steps)
    X1[0] = 1.0
    X2[0] = 1.0

    # Simulate correlated Brownian motions
    cov_matrix = np.array([[1.0, correlation], [correlation, 1.0]])
    L = np.linalg.cholesky(cov_matrix)

    for t in range(1, n_steps):
        # Generate correlated innovations
        innovations = L @ np.random.normal(0, np.sqrt(dt), 2)

        # Asset 1: standard Brownian motion
        dX1 = 0.05 * dt + 0.2 * innovations[0]  # Drift + volatility
        X1[t] = X1[t-1] * np.exp(dX1)

        # Asset 2: cointegrated with X1
        spread = np.log(X2[t-1]) - np.log(X1[t-1])
        d_spread = -kappa * (spread - mu) * dt + sigma * innovations[1]
        dX2 = dX1 + d_spread  # Common trend + spread dynamics
        X2[t] = X2[t-1] * np.exp(dX2)

    return X1, X2


def generate_pair_sample_paths(n_paths: int = 100, n_steps: int = 1000) -> List[np.ndarray]:
    """
    Generate sample paths for asset pairs.

    Args:
        n_paths: Number of sample paths
        n_steps: Steps per path

    Returns:
        List of asset pair paths (each path has shape (n_steps, 2))
    """
    pair_paths = []

    for _ in range(n_paths):
        X1, X2 = simulate_cointegrated_pair(n_steps)
        pair_path = np.column_stack([X1, X2])
        pair_paths.append(pair_path)

    return pair_paths


def classical_pairs_trading(pair_paths: List[np.ndarray]) -> dict:
    """
    Implement classical pairs trading strategy.

    Args:
        pair_paths: List of asset pair paths

    Returns:
        Strategy results dictionary
    """
    # Simple mean-reversion strategy on spread
    all_returns = []
    all_positions = []

    for pair_path in pair_paths:
        # Compute spread
        spread = np.log(pair_path[:, 0]) - np.log(pair_path[:, 1])

        # Z-score normalization
        spread_mean = np.mean(spread)
        spread_std = np.std(spread)

        # Trading signal: position in spread
        z_score = (spread - spread_mean) / spread_std
        position = -z_score  # Mean-revert

        # Compute returns (simplified)
        spread_returns = np.diff(spread)
        strategy_returns = position[:-1] * spread_returns

        all_returns.extend(strategy_returns)
        all_positions.extend(position[:-1])

    # Compute metrics
    total_return = np.sum(all_returns)
    sharpe_ratio = np.mean(all_returns) / np.std(all_returns) if np.std(all_returns) > 0 else 0

    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'avg_position': np.mean(np.abs(all_positions))
    }


def run_pair_trading_example():
    """
    Run the complete pair trading example.
    """
    print("Running Pair Trading Example")
    print("=" * 40)

    # Generate sample data
    print("Generating cointegrated pair paths...")
    pair_paths = generate_pair_sample_paths(n_paths=50, n_steps=500)

    # Initialize Sig-Factor Model (no exogenous factors)
    model = SigFactorModel(n_assets=2, n_factors=0, signature_depth=2)

    # Construct market factor processes (just assets)
    market_processes = model.construct_market_factor_process(pair_paths)

    # Fit expected signatures
    print("Fitting expected signatures...")
    model.fit_expected_signatures(market_processes)

    # Compute signature PnL attribution
    mu_sig, sigma_sig = model.compute_signature_pnl_attribution()

    # Optimize portfolio
    optimizer = SignaturePortfolioOptimizer(mu_sig, sigma_sig, n_assets=2)
    max_variance = 0.02  # 2% max variance
    optimal_coeffs = optimizer.compute_optimal_strategy(max_variance)

    # Create trading strategy
    strategy = model.create_signature_trading_strategy(optimal_coeffs)

    # Compare with classical pairs trading
    classical_results = classical_pairs_trading(pair_paths)

    print("\nResults:")
    print(".4f")
    print(".4f")
    print(f"Signature Strategy Coefficients Shape: {optimal_coeffs.shape}")

    # Plot comparison
    plt.figure(figsize=(15, 10))

    # Plot sample pair paths
    plt.subplot(2, 3, 1)
    sample_path = pair_paths[0]
    plt.plot(sample_path[:, 0], label='Asset 1')
    plt.plot(sample_path[:, 1], label='Asset 2')
    plt.title('Sample Asset Pair Paths')
    plt.legend()

    # Plot spread
    plt.subplot(2, 3, 2)
    spread = np.log(sample_path[:, 0]) - np.log(sample_path[:, 1])
    plt.plot(spread, label='Spread')
    plt.axhline(y=np.mean(spread), color='r', linestyle='--', label='Mean')
    plt.title('Asset Spread')
    plt.legend()

    # Plot efficient frontier
    variance_levels = np.linspace(0.001, 0.05, 20)
    returns, variances = optimizer.compute_efficient_frontier(variance_levels)

    plt.subplot(2, 3, 3)
    plt.plot(variances, returns, 'b-', label='Signature Efficient Frontier')
    plt.scatter(variances, returns, c='red', s=30)
    plt.xlabel('Variance')
    plt.ylabel('Expected Return')
    plt.title('Signature Efficient Frontier')
    plt.grid(True)

    # Plot strategy performance comparison
    plt.subplot(2, 3, 4)
    # Simulate signature strategy performance
    test_pairs = generate_pair_sample_paths(n_paths=1, n_steps=500)
    test_path = test_pairs[0]

    sig_positions = []
    sig_pnls = []
    current_path = test_path[:10]

    for t in range(10, len(test_path)):
        current_path = test_path[:t+1]
        position = strategy.compute_position(current_path)
        sig_positions.append(position)

        if t < len(test_path) - 1:
            returns = np.log(test_path[t+1] / test_path[t])
            pnl = np.dot(position, returns)
            sig_pnls.append(pnl)

    plt.plot(np.cumsum(sig_pnls), label='Signature Strategy')
    plt.title('Cumulative PnL Comparison')
    plt.xlabel('Time')
    plt.ylabel('Cumulative PnL')
    plt.legend()

    # Plot position evolution
    plt.subplot(2, 3, 5)
    positions_array = np.array(sig_positions)
    plt.plot(positions_array[:, 0], label='Asset 1 Position')
    plt.plot(positions_array[:, 1], label='Asset 2 Position')
    plt.title('Strategy Positions Over Time')
    plt.xlabel('Time')
    plt.ylabel('Position')
    plt.legend()

    # Plot Sharpe ratio comparison
    plt.subplot(2, 3, 6)
    strategies = ['Classical Pairs', 'Signature Trading']
    sharpe_ratios = [classical_results['sharpe_ratio'],
                    np.mean(sig_pnls) / np.std(sig_pnls) if len(sig_pnls) > 0 else 0]

    plt.bar(strategies, sharpe_ratios, color=['blue', 'green'])
    plt.title('Sharpe Ratio Comparison')
    plt.ylabel('Sharpe Ratio')
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

    print("\nPair trading example completed successfully!")


if __name__ == "__main__":
    run_pair_trading_example()
