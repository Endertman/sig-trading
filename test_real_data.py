#!/usr/bin/env python3
"""
Test Real Market Data with Chilean Tickers

Quick test script to demonstrate the Signature Trading framework
with real market data from Yahoo Finance using Chilean tickers.
"""

import sys
import os

# Add the sig_trading package to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'sig_trading'))

def main():
    print("Testing Signature Trading with Real Chilean Market Data")
    print("=" * 60)
    print("Tickers: SQM-B.SN, CHILE.SN, CFMITNIPSA.SN")
    print()

    try:
        from sig_trading.examples.real_market_data import run_real_market_data_example
        run_real_market_data_example()
        print("\n[SUCCESS] Real market data test completed successfully!")
    except Exception as e:
        print(f"[ERROR] {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())