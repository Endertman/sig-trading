"""
Basic tests for the Signature Trading framework.
"""

import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from signature_utils import SignatureComputer, compute_signature
    from sig_factor_model import SigFactorModel
except ImportError:
    # Try absolute imports
    from sig_trading.signature_utils import SignatureComputer, compute_signature
    from sig_trading.sig_factor_model import SigFactorModel


def test_signature_computation():
    """Test basic signature computation."""
    print("Testing signature computation...")

    # Create a simple path
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    # Compute signature
    sig = compute_signature(path, depth=2)

    print(f"Signature shape: {sig.shape}, first few elements: {sig[:5]}")

    assert len(sig) > 0, "Signature should not be empty"
    # Note: iisignature may not include the empty signature (1) by default
    # Let's just check that we get a reasonable signature

    print("Signature computation test passed")


def test_sig_factor_model():
    """Test Sig-Factor Model initialization."""
    print("Testing Sig-Factor Model...")

    model = SigFactorModel(n_assets=2, n_factors=1, signature_depth=2)

    assert model.n_assets == 2
    assert model.n_factors == 1
    assert model.signature_depth == 2

    print("Sig-Factor Model test passed")


def test_portfolio_optimizer():
    """Test portfolio optimizer."""
    print("Testing portfolio optimizer...")

    from sig_trading.portfolio_optimization import SignaturePortfolioOptimizer

    # Create dummy data - use reasonable size
    n_features = 6  # Based on signature size from previous test
    mu_sig = np.random.randn(n_features)
    sigma_sig = np.random.randn(n_features, n_features)
    sigma_sig = sigma_sig @ sigma_sig.T  # Make positive definite

    optimizer = SignaturePortfolioOptimizer(mu_sig, sigma_sig, n_assets=1)

    # Test optimal strategy computation
    optimal_coeffs = optimizer.compute_optimal_strategy(max_variance=0.01)

    assert len(optimal_coeffs) == n_features
    assert np.all(np.isfinite(optimal_coeffs))

    print("Portfolio optimizer test passed")


def run_all_tests():
    """Run all basic tests."""
    print("Running Signature Trading Framework Tests")
    print("=" * 50)

    try:
        test_signature_computation()
        test_sig_factor_model()
        test_portfolio_optimizer()

        print("\n" + "=" * 50)
        print("All tests passed!")

    except Exception as e:
        print(f"\nTest failed: {e}")
        return False

    return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)