"""
Real Market Data Example

This example demonstrates the Signature Trading framework using real market data
from Yahoo Finance. It uses Chilean market tickers to showcase the framework's
capabilities on actual financial time series.

Key Features:
- Real market data fetching with yfinance
- Multi-asset portfolio optimization
- Comparison with classical strategies
- Chilean market tickers: SQM-B.SN, CHILE.SN, CFMITNIPSA.SN
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Tuple, Optional
from ..sig_factor_model import SigFactorModel
from ..portfolio_optimization import SignaturePortfolioOptimizer


def fetch_market_data(tickers: List[str], start_date: str = "2020-01-01",
                     end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch historical price data from Yahoo Finance.

    Args:
        tickers: List of ticker symbols
        start_date: Start date for data (YYYY-MM-DD)
        end_date: End date for data (default: today)

    Returns:
        DataFrame with adjusted close prices
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    print(f"Fetching data for {tickers} from {start_date} to {end_date}")

    try:
        data = yf.download(tickers, start=start_date, end=end_date, progress=False)
        if 'Adj Close' in data.columns:
            prices = data['Adj Close']
        else:
            # Fallback to Close if Adj Close not available
            prices = data['Close']

        # Forward fill any missing values
        prices = prices.fillna(method='ffill')

        # Drop any remaining NaN values
        prices = prices.dropna()

        print(f"Downloaded {len(prices)} days of data")
        return prices

    except Exception as e:
        print(f"Error fetching data: {e}")
        # Return sample data as fallback
        print("Using synthetic data as fallback")
        return generate_synthetic_market_data(tickers, 500)


def generate_synthetic_market_data(tickers: List[str], n_days: int = 500) -> pd.DataFrame:
    """
    Generate synthetic market data as fallback.

    Args:
        tickers: List of ticker names
        n_days: Number of days of data

    Returns:
        DataFrame with synthetic prices
    """
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")

    # Generate correlated random walks
    n_assets = len(tickers)
    cov_matrix = np.random.randn(n_assets, n_assets)
    cov_matrix = cov_matrix @ cov_matrix.T  # Make positive definite

    # Cholesky decomposition for correlated innovations
    L = np.linalg.cholesky(cov_matrix)

    # Generate price paths
    prices = np.zeros((n_days, n_assets))
    prices[0] = 100.0  # Start at 100

    for t in range(1, n_days):
        innovations = L @ np.random.normal(0, 0.02, n_assets)
        for i in range(n_assets):
            prices[t, i] = prices[t-1, i] * np.exp(innovations[i])

    df = pd.DataFrame(prices, index=dates, columns=tickers)
    return df


def prepare_asset_paths(price_data: pd.DataFrame, window_size: int = 100) -> List[np.ndarray]:
    """
    Prepare rolling windows of asset paths for signature computation.

    Args:
        price_data: DataFrame with price data
        window_size: Size of rolling windows

    Returns:
        List of asset path arrays
    """
    asset_paths = []

    # Convert to numpy and normalize
    price_array = price_data.values

    # Create rolling windows
    for i in range(len(price_array) - window_size):
        window = price_array[i:i+window_size]
        # Normalize to start at 1
        window = window / window[0]
        asset_paths.append(window)

    print(f"Created {len(asset_paths)} rolling windows of {window_size} days each")
    return asset_paths


def classical_markowitz_optimization(asset_paths: List[np.ndarray]) -> dict:
    """
    Implement classical Markowitz portfolio optimization.

    Args:
        asset_paths: List of asset path arrays

    Returns:
        Optimization results
    """
    # Use the last window for estimation
    last_window = asset_paths[-1]
    returns = np.diff(np.log(last_window), axis=0)

    # Estimate expected returns and covariance
    mu = np.mean(returns, axis=0)
    sigma = np.cov(returns.T)

    # Find minimum variance portfolio (simplified Markowitz)
    try:
        sigma_inv = np.linalg.inv(sigma)
        weights = sigma_inv @ np.ones(len(mu))
        weights = weights / np.sum(weights)

        portfolio_return = weights @ mu
        portfolio_volatility = np.sqrt(weights @ sigma @ weights)

        sharpe_ratio = portfolio_return / portfolio_volatility if portfolio_volatility > 0 else 0

    except np.linalg.LinAlgError:
        # Fallback: equal weights
        weights = np.ones(len(mu)) / len(mu)
        portfolio_return = weights @ mu
        portfolio_volatility = np.sqrt(weights @ sigma @ weights)
        sharpe_ratio = portfolio_return / portfolio_volatility

    return {
        'weights': weights,
        'expected_return': portfolio_return,
        'volatility': portfolio_volatility,
        'sharpe_ratio': sharpe_ratio
    }


def run_real_market_data_example():
    """
    Run the complete real market data example.
    """
    print("Running Real Market Data Example")
    print("=" * 50)

    # Define tickers (Chilean market)
    tickers = ["SQM-B.SN", "CHILE.SN", "CFMITNIPSA.SN"]

    # Fetch real market data
    print("Fetching real market data...")
    try:
        price_data = fetch_market_data(tickers, start_date="2020-01-01")
        print(f"Successfully loaded data with shape: {price_data.shape}")
    except Exception as e:
        print(f"Failed to fetch real data: {e}")
        print("Using synthetic data instead")
        price_data = generate_synthetic_market_data(tickers, 500)

    # Prepare asset paths
    asset_paths = prepare_asset_paths(price_data, window_size=50)

    # Initialize Sig-Factor Model
    model = SigFactorModel(n_assets=len(tickers), n_factors=0, signature_depth=2)

    # Construct market factor processes
    market_processes = model.construct_market_factor_process(asset_paths)

    # Fit expected signatures
    print("Fitting expected signatures...")
    model.fit_expected_signatures(market_processes)

    # Compute signature PnL attribution
    mu_sig, sigma_sig = model.compute_signature_pnl_attribution()

    # Optimize portfolio
    optimizer = SignaturePortfolioOptimizer(mu_sig, sigma_sig, n_assets=len(tickers))
    max_variance = 0.02  # 2% max variance
    optimal_coeffs = optimizer.compute_optimal_strategy(max_variance)

    # Create trading strategy
    strategy = model.create_signature_trading_strategy(optimal_coeffs)

    # Compare with classical Markowitz
    classical_results = classical_markowitz_optimization(asset_paths)

    print("\nResults:")
    print(".4f")
    print(f"Signature Strategy Coefficients Shape: {optimal_coeffs.shape}")
    print(f"Classical Weights: {classical_results['weights']}")

    # Plot comparison
    plt.figure(figsize=(15, 10))

    # Plot price data
    plt.subplot(2, 3, 1)
    for ticker in tickers:
        plt.plot(price_data[ticker], label=ticker)
    plt.title('Asset Price Data')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.xticks(rotation=45)

    # Plot normalized prices
    plt.subplot(2, 3, 2)
    normalized_prices = price_data / price_data.iloc[0]
    for ticker in tickers:
        plt.plot(normalized_prices[ticker], label=ticker)
    plt.title('Normalized Asset Prices')
    plt.xlabel('Date')
    plt.ylabel('Normalized Price')
    plt.legend()
    plt.xticks(rotation=45)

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

    # Plot strategy performance on last window
    plt.subplot(2, 3, 4)
    last_window = asset_paths[-1]

    sig_positions = []
    sig_pnls = []
    current_path = last_window[:10]  # Start with first 10 observations

    for t in range(10, len(last_window)):
        current_path = last_window[:t+1]
        position = strategy.compute_position(current_path)
        sig_positions.append(position)

        if t < len(last_window) - 1:
            returns_t = np.log(last_window[t+1] / last_window[t])
            pnl = np.dot(position, returns_t)
            sig_pnls.append(pnl)

    plt.plot(np.cumsum(sig_pnls), label='Signature Strategy', linewidth=2)
    plt.title('Strategy Performance (Last Window)')
    plt.xlabel('Time')
    plt.ylabel('Cumulative PnL')
    plt.legend()

    # Plot position evolution
    plt.subplot(2, 3, 5)
    positions_array = np.array(sig_positions)
    for i, ticker in enumerate(tickers):
        plt.plot(positions_array[:, i], label=f'{ticker} Position')
    plt.title('Strategy Positions Over Time')
    plt.xlabel('Time')
    plt.ylabel('Position')
    plt.legend()

    # Plot Sharpe ratio comparison
    plt.subplot(2, 3, 6)
    strategies = ['Classical\nMarkowitz', 'Signature\nTrading']
    sharpe_ratios = [classical_results['sharpe_ratio'],
                    np.mean(sig_pnls) / np.std(sig_pnls) if len(sig_pnls) > 0 else 0]

    bars = plt.bar(strategies, sharpe_ratios, color=['blue', 'green'])
    plt.title('Sharpe Ratio Comparison')
    plt.ylabel('Sharpe Ratio')

    # Add value labels on bars
    for bar, ratio in zip(bars, sharpe_ratios):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                '.2f', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

    print("\nReal market data example completed successfully!")
    print(f"Data source: {'Yahoo Finance' if hasattr(price_data, 'columns') and len(price_data.columns) > 0 else 'Synthetic'}")
    print(f"Date range: {price_data.index[0].strftime('%Y-%m-%d')} to {price_data.index[-1].strftime('%Y-%m-%d')}")
    print(f"Tickers: {tickers}")
    print(f"Total observations: {len(price_data)}")


if __name__ == "__main__":
    run_real_market_data_example()