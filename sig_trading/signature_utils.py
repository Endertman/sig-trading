"""
Signature Utilities

This module provides utilities for computing rough path signatures of time-series data.
Signatures capture the path-dependent structure of stochastic processes, enabling
pathwise analysis in trading strategies.

Key Features:
- Computation of truncated signatures using iisignature
- Lead-lag transformation for Hoff process
- Time-augmented path construction
- Expected signature estimation from sample paths
"""

import numpy as np
import iisignature as iisig
from typing import List, Tuple, Optional, Union


def compute_signature(path: np.ndarray, depth: int = 2) -> np.ndarray:
    """
    Compute the truncated signature of a path up to given depth.

    Args:
        path: Array of shape (n_steps, n_dimensions) representing the path
        depth: Maximum depth of the signature to compute

    Returns:
        Truncated signature as a 1D array
    """
    if path.ndim == 1:
        path = path.reshape(-1, 1)

    # Ensure path starts at origin for signature computation
    path = path - path[0]

    # Compute signature using iisignature
    sig = iisig.sig(path, depth)

    return sig


def time_augment_path(path: np.ndarray, time_steps: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Augment a path with time parameter.

    Args:
        path: Array of shape (n_steps, n_dimensions)
        time_steps: Optional time steps, defaults to uniform [0,1]

    Returns:
        Time-augmented path of shape (n_steps, n_dimensions + 1)
    """
    if path.ndim == 1:
        path = path.reshape(-1, 1)

    n_steps = path.shape[0]

    if time_steps is None:
        time_steps = np.linspace(0, 1, n_steps)

    time_col = time_steps.reshape(-1, 1)
    augmented_path = np.concatenate([time_col, path], axis=1)

    return augmented_path


def lead_lag_transform(path: np.ndarray) -> np.ndarray:
    """
    Apply the Hoff lead-lag transformation to a path.

    Args:
        path: Time-augmented path of shape (n_steps, n_dimensions)

    Returns:
        Lead-lag transformed path of shape (2*n_steps - 2, 2*n_dimensions)
    """
    if path.ndim == 1:
        path = path.reshape(-1, 1)

    n_steps, n_dims = path.shape

    # Create lead and lag components
    lead = np.zeros((2 * n_steps - 2, n_dims))
    lag = np.zeros((2 * n_steps - 2, n_dims))

    for i in range(n_steps - 1):
        # Lead component
        lead[2*i] = path[i]
        lead[2*i + 1] = path[i + 1]

        # Lag component
        lag[2*i] = path[i]
        lag[2*i + 1] = path[i]

    # Combine lead and lag
    ll_path = np.concatenate([lead, lag], axis=1)

    return ll_path


def compute_expected_signature(paths: List[np.ndarray], depth: int = 2,
                             time_augment: bool = True) -> np.ndarray:
    """
    Compute the expected signature from a collection of sample paths.

    Args:
        paths: List of path arrays, each of shape (n_steps, n_dimensions)
        depth: Maximum signature depth
        time_augment: Whether to time-augment paths before signature computation

    Returns:
        Expected signature as a 1D array
    """
    signatures = []

    for path in paths:
        if time_augment:
            aug_path = time_augment_path(path)
        else:
            aug_path = path

        sig = compute_signature(aug_path, depth)
        signatures.append(sig)

    # Compute empirical expectation
    expected_sig = np.mean(signatures, axis=0)

    return expected_sig


def compute_lead_lag_signature(paths: List[np.ndarray], depth: int = 2) -> np.ndarray:
    """
    Compute the expected lead-lag signature from sample paths.

    Args:
        paths: List of path arrays
        depth: Maximum signature depth

    Returns:
        Expected lead-lag signature
    """
    ll_signatures = []

    for path in paths:
        # Time-augment the path
        aug_path = time_augment_path(path)

        # Apply lead-lag transformation
        ll_path = lead_lag_transform(aug_path)

        # Compute signature of lead-lag path
        sig = compute_signature(ll_path, depth)
        ll_signatures.append(sig)

    # Compute empirical expectation
    expected_ll_sig = np.mean(ll_signatures, axis=0)

    return expected_ll_sig


def shuffle_product(sig1: np.ndarray, sig2: np.ndarray, depth: int) -> np.ndarray:
    """
    Compute the shuffle product of two signatures.

    Args:
        sig1: First signature
        sig2: Second signature
        depth: Maximum depth for the result

    Returns:
        Shuffle product signature
    """
    # This is a simplified implementation - full shuffle product requires tensor algebra
    # For now, return concatenation (not mathematically correct but for demonstration)
    # TODO: Implement proper shuffle product using tensor algebra
    return np.concatenate([sig1, sig2])


class SignatureComputer:
    """
    Class for computing and managing signatures of financial time series.
    """

    def __init__(self, depth: int = 2, time_augment: bool = True):
        """
        Initialize the signature computer.

        Args:
            depth: Maximum signature depth
            time_augment: Whether to time-augment paths
        """
        self.depth = depth
        self.time_augment = time_augment

    def compute_path_signature(self, path: np.ndarray) -> np.ndarray:
        """
        Compute signature of a single path.

        Args:
            path: Path array

        Returns:
            Signature array
        """
        if self.time_augment:
            path = time_augment_path(path)

        return compute_signature(path, self.depth)

    def compute_batch_signatures(self, paths: List[np.ndarray]) -> List[np.ndarray]:
        """
        Compute signatures for a batch of paths.

        Args:
            paths: List of path arrays

        Returns:
            List of signature arrays
        """
        return [self.compute_path_signature(path) for path in paths]

    def compute_expected_signature(self, paths: List[np.ndarray]) -> np.ndarray:
        """
        Compute expected signature from sample paths.

        Args:
            paths: List of path arrays

        Returns:
            Expected signature
        """
        return compute_expected_signature(paths, self.depth, self.time_augment)