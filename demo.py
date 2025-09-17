#!/usr/bin/env python3
"""
Signature Trading Framework - Complete Demonstration

This script runs all examples from the Signature Trading framework,
demonstrating the key features and capabilities on both synthetic and real data.
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add the sig_trading package to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'sig_trading'))

def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)

def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = ['numpy', 'scipy', 'matplotlib', 'iisignature']
    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print("Warning: Missing required packages:", missing_packages)
        print("Please install with: pip install -r requirements.txt")
        return False

    return True

def run_exogenous_signal_demo():
    """Run the exogenous signal trading demonstration."""
    print_header("EXOGENOUS SIGNAL TRADING DEMONSTRATION")

    try:
        from sig_trading.examples.exogenous_signal_trading import run_exogenous_signal_example
        run_exogenous_signal_example()
    except Exception as e:
        print(f"Error in exogenous signal demo: {e}")

def run_pair_trading_demo():
    """Run the pair trading demonstration."""
    print_header("PAIR TRADING DEMONSTRATION")

    try:
        from sig_trading.examples.pair_trading import run_pair_trading_example
        run_pair_trading_example()
    except Exception as e:
        print(f"Error in pair trading demo: {e}")

def run_momentum_trading_demo():
    """Run the momentum trading demonstration."""
    print_header("MOMENTUM TRADING DEMONSTRATION")

    try:
        from sig_trading.examples.momentum_trading import run_momentum_trading_example
        run_momentum_trading_example()
    except Exception as e:
        print(f"Error in momentum trading demo: {e}")

def run_real_data_demo():
    """Run demonstration on real market data."""
    print_header("REAL MARKET DATA DEMONSTRATION")

    try:
        from sig_trading.examples.real_market_data import run_real_market_data_example
        run_real_market_data_example()
    except Exception as e:
        print(f"Error in real data demo: {e}")
        print("Falling back to synthetic data demonstration")
        try:
            from sig_trading.examples.exogenous_signal_trading import run_exogenous_signal_example
            run_exogenous_signal_example()
        except Exception as e2:
            print(f"Fallback also failed: {e2}")

def main():
    """Main demonstration function."""
    print("Signature Trading Framework - Complete Demonstration")
    print("Based on: 'Signature Trading: A Path-Dependent Extension of")
    print("          the Mean-Variance Framework with Exogenous Signals'")
    print("\nThis framework uses rough path signatures to incorporate")
    print("path-dependencies in portfolio optimization.\n")

    # Check dependencies
    if not check_dependencies():
        return

    # Run demonstrations
    try:
        run_exogenous_signal_demo()
        input("\nPress Enter to continue to pair trading demo...")

        run_pair_trading_demo()
        input("\nPress Enter to continue to momentum trading demo...")

        run_momentum_trading_demo()
        input("\nPress Enter to continue to real data demo...")

        run_real_data_demo()

    except KeyboardInterrupt:
        print("\n\nDemonstration interrupted by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")

    print_header("DEMONSTRATION COMPLETE")
    print("Thank you for exploring the Signature Trading framework!")
    print("\nKey takeaways:")
    print("• Signatures capture path-dependent dynamics")
    print("• Linear functionals provide tractable optimization")
    print("• Framework extends classical factor models")
    print("• Superior performance on complex trading strategies")
    print("\nFor more details, see the README.md and paper.")

if __name__ == "__main__":
    main()