# Signature Trading Framework

A complete Python implementation of the "Signature Trading" framework from the paper:

**"Signature Trading: A Path-Dependent Extension of the Mean-Variance Framework with Exogenous Signals"**

This framework uses rough path signatures to incorporate path-dependencies in joint signal-asset dynamics, providing a novel method for portfolio optimization that extends traditional factor models.

## Overview

Signature Trading represents trading strategies as linear functionals on the signature of path trajectories. This approach:

- **Captures path-dependencies**: Naturally incorporates temporal relationships and non-Markovian dynamics
- **Handles exogenous signals**: Integrates market factors and signals into the optimization
- **Provides explicit solutions**: Derives closed-form optimal strategies under mean-variance criteria
- **Ensures tractability**: Maintains computational efficiency while capturing complex dynamics

## Key Features

- **Rough Path Signatures**: Computation of truncated signatures using iisignature library
- **Sig-Factor Model**: Extension of classical factor models with path-dependent dynamics
- **Portfolio Optimization**: Mean-variance optimization with drawdown control
- **Multiple Strategies**: Examples for exogenous signals, pairs trading, and momentum strategies
- **Synthetic & Real Data**: Demonstrations on both simulated and market data

## Installation

```bash
pip install -r requirements.txt
```

### Dependencies

- `iisignature`: For signature computation
- `numpy`: Numerical computations
- `scipy`: Optimization and scientific computing
- `pandas`: Data manipulation
- `matplotlib`: Visualization
- `yfinance`: Real market data (optional)
- `torch`: Deep learning utilities (optional)

## Project Structure

```
sig_trading/
├── __init__.py                 # Package initialization
├── signature_utils.py          # Signature computation utilities
├── sig_factor_model.py         # Sig-Factor Model implementation
├── portfolio_optimization.py   # Mean-variance optimization
├── examples/
│   ├── exogenous_signal_trading.py  # Trading with exogenous signals
│   ├── pair_trading.py              # Pairs trading strategies
│   └── momentum_trading.py          # Momentum trading strategies
└── tests/                      # Unit tests (future)
```

## Quick Start

```python
from sig_trading import SigFactorModel, SignaturePortfolioOptimizer

# Initialize model
model = SigFactorModel(n_assets=2, n_factors=1, signature_depth=2)

# Fit on sample paths
model.fit_expected_signatures(sample_paths)

# Compute optimal strategy
mu_sig, sigma_sig = model.compute_signature_pnl_attribution()
optimizer = SignaturePortfolioOptimizer(mu_sig, sigma_sig, n_assets=2)
optimal_coeffs = optimizer.compute_optimal_strategy(max_variance=0.01)

# Create trading strategy
strategy = model.create_signature_trading_strategy(optimal_coeffs)
```

## Examples

### Exogenous Signal Trading

Demonstrates trading under the influence of an exogenous signal with path-dependent impact:

```python
from sig_trading.examples.exogenous_signal_trading import run_exogenous_signal_example
run_exogenous_signal_example()
```

### Pairs Trading

Shows how signature trading captures mean-reverting relationships between assets:

```python
from sig_trading.examples.pair_trading import run_pair_trading_example
run_pair_trading_example()
```

### Momentum Trading

Illustrates trend-following strategies using signature approximations of technical indicators:

```python
from sig_trading.examples.momentum_trading import run_momentum_trading_example
run_momentum_trading_example()
```

## Mathematical Foundation

### Signature Transform

For a path X: [0,T] → R^d, the signature up to level N is:

```
X^≤N = (1, X¹, X², ..., X^N)
```

where X^k ∈ (R^d)^⊗k contains all k-fold iterated integrals.

### Sig-Factor Model

Trading strategies are represented as:

```
ξ_t = ⟨ℓ, X_{0,t}⟩
```

where ℓ is a linear functional on the signature space.

### Optimal Strategy

The mean-variance optimal strategy satisfies:

```
ℓ* = (Σ_sig)^{-1} μ_sig / (2λ)
```

where λ is chosen to satisfy the variance constraint.

## Advantages over Classical Methods

1. **Path-Dependence**: Captures autocorrelation and temporal dependencies
2. **Model-Free**: No assumptions about underlying stochastic processes
3. **Exogenous Signals**: Natural incorporation of market factors
4. **Explicit Solutions**: Closed-form expressions for optimal strategies
5. **Robustness**: Handles heteroskedastic and asymmetric residuals

## Performance Comparison

The framework typically shows superior performance compared to classical factor models:

- Better Sharpe ratios on path-dependent strategies
- Improved handling of regime changes
- Natural drawdown control through dynamic optimization

## Future Extensions

- Higher-order signature computations
- Neural network approximations of signature functionals
- Real-time trading implementations
- Multi-asset portfolio extensions
- Risk management integrations

## References

1. Futter, O., Horvath, B., & Wiese, M. (2023). Signature Trading: A Path-Dependent Extension of the Mean-Variance Framework with Exogenous Signals.

2. Lyons, T. (1998). Differential equations driven by rough signals. Revista Matemática Iberoamericana.

3. Chevyrev, I., & Lyons, T. (2016). Characteristic functions of measures on geometric rough paths.

## License

This implementation is provided for educational and research purposes. Please cite the original paper when using this framework in academic work.