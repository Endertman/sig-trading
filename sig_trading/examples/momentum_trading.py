"""
Momentum Trading Example

This example demonstrates momentum trading strategies using the Signature Trading framework.
Momentum strategies capitalize on the tendency of assets that have performed well (poorly)
in the past to continue performing well (poorly) in the future.

Key Features:
- Trend-following behavior
- MACD-like indicators via signatures
- Comparison with classical momentum strategies
- Path-dependent trend capture
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
from ..sig_factor_model import SigFactorModel
from ..portfolio_optimization import SignaturePortfolioOptimizer


def simulate_trending_asset(n_steps: int = 1000, trend_strength: float = 0.02,
                          volatility: float = 0.3, regime_changes: int = 3) -> np.ndarray:
    """
    Simulate an asset with trending behavior and regime changes.

    Args:
        n_steps: Number of time steps
        trend_strength: Strength of trending behavior
        volatility: Asset volatility
        regime_changes: Number of regime changes

    Returns:
        Asset price path
    """
    dt = 1.0 / n_steps
    X = np.zeros(n_steps)
    X[0] = 1.0

    # Define trend regimes
    regime_length = n_steps // (regime_changes + 1)
    trends = []

    for i in range(regime_changes + 1):
        # Alternate between positive and negative trends
        trend = trend_strength * (-1) ** i
        trends.extend([trend] * regime_length)

    # Trim to exact length
    trends = trends[:n_steps]

    for t in range(1, n_steps):
        # Trend component + noise
        dX = trends[t] * dt + volatility * np.sqrt(dt) * np.random.normal()
        X[t] = X[t-1] * np.exp(dX)

    return X


def generate_momentum_sample_paths(n_paths: int = 100, n_steps: int = 1000) -> List[np.ndarray]:
    """
    Generate sample paths for momentum trading.

    Args:
        n_paths: Number of sample paths
        n_steps: Steps per path

    Returns:
        List of asset paths
    """
    paths = []

    for _ in range(n_paths):
        path = simulate_trending_asset(n_steps)
        paths.append(path.reshape(-1, 1))  # Single asset

    return paths


def classical_momentum_strategy(paths: List[np.ndarray], lookback: int = 20) -> dict:
    """
    Implement classical momentum strategy.

    Args:
        paths: List of asset paths
        lookback: Lookback period for momentum calculation

    Returns:
        Strategy results dictionary
    """
    all_returns = []
    all_positions = []

    for path in paths:
        prices = path.flatten()
        returns = np.diff(np.log(prices))

        # Momentum signal: cumulative return over lookback
        momentum = np.zeros(len(returns))

        for t in range(lookback, len(returns)):
            momentum[t] = np.sum(returns[t-lookback:t])

        # Position: proportional to momentum
        positions = np.zeros(len(momentum))
        positions[momentum > 0] = 1.0  # Long
        positions[momentum < 0] = -1.0  # Short

        # Strategy returns
        strategy_returns = positions * returns[lookback:]

        all_returns.extend(strategy_returns)
        all_positions.extend(positions)

    # Compute metrics
    total_return = np.sum(all_returns)
    sharpe_ratio = np.mean(all_returns) / np.std(all_returns) if np.std(all_returns) > 0 else 0

    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'avg_position': np.mean(np.abs(all_positions))
    }


def macd_like_signature_strategy(paths: List[np.ndarray]) -> dict:
    """
    Implement a MACD-like strategy using signature approximation.

    Args:
        paths: List of asset paths

    Returns:
        Strategy results dictionary
    """
    # This is a simplified approximation - in practice would learn
    # the signature functional corresponding to MACD

    all_returns = []
    all_positions = []

    for path in paths:
        prices = path.flatten()
        returns = np.diff(np.log(prices))

        # Simplified MACD approximation using moving averages
        short_ma = np.convolve(returns, np.ones(10)/10, mode='valid')
        long_ma = np.convolve(returns, np.ones(30)/30, mode='valid')

        # MACD signal
        macd = short_ma[-len(long_ma):] - long_ma

        # Signal line (EMA of MACD)
        signal = np.convolve(macd, np.ones(9)/9, mode='valid')

        # Trading signal
        macd_signal = macd[-len(signal):] - signal

        # Position based on MACD crossover
        positions = np.zeros(len(macd_signal))
        positions[macd_signal > 0] = 1.0
        positions[macd_signal < 0] = -1.0

        # Strategy returns
        strategy_returns = positions * returns[-len(positions):]

        all_returns.extend(strategy_returns)
        all_positions.extend(positions)

    # Compute metrics
    total_return = np.sum(all_returns)
    sharpe_ratio = np.mean(all_returns) / np.std(all_returns) if np.std(all_returns) > 0 else 0

    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'avg_position': np.mean(np.abs(all_positions))
    }


def run_momentum_trading_example():
    """
    Run the complete momentum trading example.
    """
    print("Running Momentum Trading Example")
    print("=" * 40)

    # Generate sample data
    print("Generating trending asset paths...")
    asset_paths = generate_momentum_sample_paths(n_paths=50, n_steps=500)

    # Initialize Sig-Factor Model (no exogenous factors)
    model = SigFactorModel(n_assets=1, n_factors=0, signature_depth=3)

    # Construct market factor processes
    market_processes = model.construct_market_factor_process(asset_paths)

    # Fit expected signatures
    print("Fitting expected signatures...")
    model.fit_expected_signatures(market_processes)

    # Compute signature PnL attribution
    mu_sig, sigma_sig = model.compute_signature_pnl_attribution()

    # Optimize portfolio
    optimizer = SignaturePortfolioOptimizer(mu_sig, sigma_sig, n_assets=1)
    max_variance = 0.015  # 1.5% max variance
    optimal_coeffs = optimizer.compute_optimal_strategy(max_variance)

    # Create trading strategy
    strategy = model.create_signature_trading_strategy(optimal_coeffs)

    # Compare with classical strategies
    classical_results = classical_momentum_strategy(asset_paths)
    macd_results = macd_like_signature_strategy(asset_paths)

    print("\nResults:")
    print(".4f")
    print(".4f")
    print(f"Signature Strategy Coefficients Shape: {optimal_coeffs.shape}")

    # Plot comparison
    plt.figure(figsize=(15, 10))

    # Plot sample trending path
    plt.subplot(2, 3, 1)
    sample_path = asset_paths[0].flatten()
    plt.plot(sample_path, label='Asset Price')
    plt.title('Sample Trending Asset Path')
    plt.xlabel('Time')
    plt.ylabel('Price')

    # Plot returns
    plt.subplot(2, 3, 2)
    returns = np.diff(np.log(sample_path))
    plt.plot(returns, label='Returns')
    plt.title('Asset Returns')
    plt.xlabel('Time')
    plt.ylabel('Return')

    # Plot efficient frontier
    variance_levels = np.linspace(0.001, 0.05, 20)
    returns_frontier, variances = optimizer.compute_efficient_frontier(variance_levels)

    plt.subplot(2, 3, 3)
    plt.plot(variances, returns_frontier, 'b-', label='Signature Efficient Frontier')
    plt.scatter(variances, returns_frontier, c='red', s=30)
    plt.xlabel('Variance')
    plt.ylabel('Expected Return')
    plt.title('Signature Efficient Frontier')
    plt.grid(True)

    # Plot strategy performance comparison
    plt.subplot(2, 3, 4)
    # Simulate signature strategy performance
    test_paths = generate_momentum_sample_paths(n_paths=1, n_steps=500)
    test_path = test_paths[0].flatten()

    sig_positions = []
    sig_pnls = []
    current_path = test_path[:20].reshape(-1, 1)  # Start with first 20 observations

    for t in range(20, len(test_path)):
        current_path = test_path[:t+1].reshape(-1, 1)
        position = strategy.compute_position(current_path)
        sig_positions.append(position[0])

        if t < len(test_path) - 1:
            asset_return = np.log(test_path[t+1] / test_path[t])
            pnl = position[0] * asset_return
            sig_pnls.append(pnl)

    plt.plot(np.cumsum(sig_pnls), label='Signature Momentum', linewidth=2)
    plt.title('Cumulative PnL Comparison')
    plt.xlabel('Time')
    plt.ylabel('Cumulative PnL')
    plt.legend()

    # Plot position evolution
    plt.subplot(2, 3, 5)
    plt.plot(sig_positions, label='Signature Position')
    plt.title('Strategy Position Over Time')
    plt.xlabel('Time')
    plt.ylabel('Position')
    plt.legend()

    # Plot Sharpe ratio comparison
    plt.subplot(2, 3, 6)
    strategies = ['Classical\nMomentum', 'MACD-like', 'Signature\nMomentum']
    sharpe_ratios = [classical_results['sharpe_ratio'],
                    macd_results['sharpe_ratio'],
                    np.mean(sig_pnls) / np.std(sig_pnls) if len(sig_pnls) > 0 else 0]

    bars = plt.bar(strategies, sharpe_ratios, color=['blue', 'orange', 'green'])
    plt.title('Sharpe Ratio Comparison')
    plt.ylabel('Sharpe Ratio')
    plt.xticks(rotation=45)

    # Add value labels on bars
    for bar, ratio in zip(bars, sharpe_ratios):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                '.2f', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

    print("\nMomentum trading example completed successfully!")


if __name__ == "__main__":
    run_momentum_trading_example()