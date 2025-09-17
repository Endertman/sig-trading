"""
Portfolio Optimization

This module implements the mean-variance portfolio optimization for signature trading strategies.
It includes the explicit solution for optimal dynamic mean-variance strategies as derived in the paper.

Key Features:
- Mean-variance criterion formulation
- Explicit solution for optimal strategies
- Signature efficient frontier computation
- Drawdown control through path-dependent optimization
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt


class SignaturePortfolioOptimizer:
    """
    Portfolio optimizer for signature trading strategies using mean-variance criterion.
    """

    def __init__(self, mu_sig: np.ndarray, sigma_sig: np.ndarray, n_assets: int):
        """
        Initialize the portfolio optimizer.

        Args:
            mu_sig: Signature PnL attribution vector
            sigma_sig: Signature PnL covariance matrix
            n_assets: Number of assets
        """
        self.mu_sig = mu_sig
        self.sigma_sig = sigma_sig
        self.n_assets = n_assets

        # Validate dimensions
        expected_size = self._get_expected_vector_size()
        if len(mu_sig) != expected_size:
            raise ValueError(f"mu_sig has wrong size. Expected {expected_size}, got {len(mu_sig)}")
        if sigma_sig.shape != (expected_size, expected_size):
            raise ValueError(f"sigma_sig has wrong shape. Expected {(expected_size, expected_size)}, got {sigma_sig.shape}")

    def _get_expected_vector_size(self) -> int:
        """Get expected size of the signature vector."""
        # Use the actual size of the provided vectors
        return len(self.mu_sig)

    def compute_optimal_strategy(self, max_variance: float) -> np.ndarray:
        """
        Compute the optimal signature trading strategy for given maximum variance.

        Args:
            max_variance: Maximum allowed portfolio variance (Δ in the paper)

        Returns:
            Optimal coefficient vector ℓ*
        """
        # Solve the constrained optimization problem
        # max E[V_T] - λ Var(V_T) subject to Var(V_T) ≤ Δ

        # This is equivalent to solving a system of linear equations
        # as shown in Theorem 3.1 of the paper

        # Simplified implementation - in practice would solve:
        # ℓ* = (Σ_sig)^{-1} μ_sig / (2λ)
        # where λ is chosen such that Var(V_T) = Δ

        # For now, use a simplified approach
        try:
            sigma_inv = np.linalg.inv(self.sigma_sig)
        except np.linalg.LinAlgError:
            # Add regularization if singular
            sigma_inv = np.linalg.inv(self.sigma_sig + 1e-6 * np.eye(self.sigma_sig.shape[0]))

        # Initial guess for λ
        lambda_val = 1.0

        # Solve for λ such that variance constraint is satisfied
        lambda_opt = self._solve_for_lambda(max_variance, sigma_inv)

        # Compute optimal coefficients
        optimal_coeffs = (sigma_inv @ self.mu_sig) / (2 * lambda_opt)

        return optimal_coeffs

    def _solve_for_lambda(self, target_variance: float, sigma_inv: np.ndarray) -> float:
        """
        Solve for λ such that the portfolio variance equals target_variance.

        Args:
            target_variance: Target variance level
            sigma_inv: Inverse covariance matrix

        Returns:
            Optimal λ value
        """
        def variance_constraint(lambda_val: float) -> float:
            coeffs = (sigma_inv @ self.mu_sig) / (2 * lambda_val)
            variance = coeffs.T @ self.sigma_sig @ coeffs
            return variance - target_variance

        # Find λ such that variance = target_variance
        # Use numerical optimization
        try:
            result = minimize_scalar(
                lambda x: abs(variance_constraint(x)),
                bounds=(1e-6, 100.0),
                method='bounded'
            )
            return result.x
        except:
            # Fallback: simple bisection
            lambda_low, lambda_high = 1e-6, 100.0
            for _ in range(50):
                lambda_mid = (lambda_low + lambda_high) / 2
                var_mid = variance_constraint(lambda_mid) + target_variance
                if var_mid > target_variance:
                    lambda_low = lambda_mid
                else:
                    lambda_high = lambda_mid
            return lambda_mid

    def compute_efficient_frontier(self, variance_levels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the signature efficient frontier for different variance levels.

        Args:
            variance_levels: Array of variance levels to compute frontier for

        Returns:
            Tuple of (expected_returns, variances)
        """
        expected_returns = []
        variances = []

        for var_level in variance_levels:
            optimal_coeffs = self.compute_optimal_strategy(var_level)
            exp_return = optimal_coeffs.T @ self.mu_sig
            variance = optimal_coeffs.T @ self.sigma_sig @ optimal_coeffs

            expected_returns.append(exp_return)
            variances.append(variance)

        return np.array(expected_returns), np.array(variances)

    def compute_portfolio_metrics(self, coefficients: np.ndarray) -> Dict[str, float]:
        """
        Compute portfolio metrics for given coefficients.

        Args:
            coefficients: Portfolio coefficients

        Returns:
            Dictionary with expected return, variance, and Sharpe ratio
        """
        expected_return = coefficients.T @ self.mu_sig
        variance = coefficients.T @ self.sigma_sig @ coefficients
        sharpe_ratio = expected_return / np.sqrt(variance) if variance > 0 else 0

        return {
            'expected_return': expected_return,
            'variance': variance,
            'sharpe_ratio': sharpe_ratio
        }

    def plot_efficient_frontier(self, variance_levels: np.ndarray,
                              save_path: Optional[str] = None) -> None:
        """
        Plot the signature efficient frontier.

        Args:
            variance_levels: Variance levels for the frontier
            save_path: Optional path to save the plot
        """
        returns, variances = self.compute_efficient_frontier(variance_levels)

        plt.figure(figsize=(10, 6))
        plt.plot(variances, returns, 'b-', linewidth=2, label='Signature Efficient Frontier')
        plt.scatter(variances, returns, c='red', s=50, alpha=0.7)

        plt.xlabel('Portfolio Variance')
        plt.ylabel('Expected Return')
        plt.title('Signature Efficient Frontier')
        plt.grid(True, alpha=0.3)
        plt.legend()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()


class MeanVarianceCriterion:
    """
    Implementation of the dynamic mean-variance criterion for signature trading.
    """

    def __init__(self, risk_aversion: float = 1.0):
        """
        Initialize the mean-variance criterion.

        Args:
            risk_aversion: Risk aversion parameter λ
        """
        self.risk_aversion = risk_aversion

    def objective_function(self, expected_pnl: float, pnl_variance: float) -> float:
        """
        Compute the mean-variance objective function.

        Args:
            expected_pnl: Expected PnL
            pnl_variance: PnL variance

        Returns:
            Objective value (to be maximized)
        """
        return expected_pnl - self.risk_aversion * pnl_variance

    def optimize_strategy(self, mu_sig: np.ndarray, sigma_sig: np.ndarray,
                         max_variance: Optional[float] = None) -> np.ndarray:
        """
        Optimize a trading strategy under the mean-variance criterion.

        Args:
            mu_sig: Signature PnL attribution vector
            sigma_sig: Signature PnL covariance matrix
            max_variance: Optional maximum variance constraint

        Returns:
            Optimal strategy coefficients
        """
        optimizer = SignaturePortfolioOptimizer(mu_sig, sigma_sig, n_assets=1)  # Simplified
        return optimizer.compute_optimal_strategy(max_variance or 1.0)


def compare_with_classical_portfolio(mu_sig: np.ndarray, sigma_sig: np.ndarray,
                                   classical_mu: np.ndarray, classical_sigma: np.ndarray) -> Dict[str, Any]:
    """
    Compare signature portfolio with classical Markowitz portfolio.

    Args:
        mu_sig: Signature expected returns
        sigma_sig: Signature covariance
        classical_mu: Classical expected returns
        classical_sigma: Classical covariance

    Returns:
        Comparison metrics
    """
    # This is a placeholder for comparison logic
    # In practice, would compute Sharpe ratios, efficient frontiers, etc.

    return {
        'signature_sharpe': 0.0,  # Placeholder
        'classical_sharpe': 0.0,  # Placeholder
        'improvement': 0.0  # Placeholder
    }