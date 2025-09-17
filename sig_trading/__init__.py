"""
Signature Trading Framework

A Python implementation of the "Signature Trading" framework from the paper:
"Signature Trading: A Path-Dependent Extension of the Mean-Variance Framework with Exogenous Signals"

This framework uses rough path signatures to incorporate path-dependencies in joint signal-asset dynamics,
providing a novel method for portfolio optimization that extends traditional factor models.

Modules:
- signature_utils: Utilities for computing rough path signatures
- sig_factor_model: Implementation of the Sig-Factor Model
- portfolio_optimization: Mean-variance portfolio optimization with signatures
- examples: Example implementations for various trading strategies
"""

__version__ = "1.0.0"
__author__ = "Kilo Code"

from . import signature_utils
from . import sig_factor_model
from . import portfolio_optimization

__all__ = [
    "signature_utils",
    "sig_factor_model",
    "portfolio_optimization",
]