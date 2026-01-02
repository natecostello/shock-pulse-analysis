"""
Input validation utilities for shock pulse analysis.

This module provides validation functions for signal and time arrays
used throughout the package.
"""

import numpy as np


def validate_signal_time(signal: np.ndarray, time: np.ndarray) -> None:
    """
    Validate signal and time arrays for shock pulse analysis.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.

    Raises
    ------
    TypeError
        If signal or time is not a numpy ndarray.
    ValueError
        If arrays are empty, have different lengths, or are not 1D.
    """
    # Check types
    if not isinstance(signal, np.ndarray):
        raise TypeError(f"signal must be numpy ndarray, got {type(signal).__name__}")
    if not isinstance(time, np.ndarray):
        raise TypeError(f"time must be numpy ndarray, got {type(time).__name__}")

    # Check dimensions
    if signal.ndim != 1:
        raise ValueError(f"signal must be 1D array, got {signal.ndim}D")
    if time.ndim != 1:
        raise ValueError(f"time must be 1D array, got {time.ndim}D")

    # Check non-empty
    if len(signal) == 0:
        raise ValueError("signal array is empty")
    if len(time) == 0:
        raise ValueError("time array is empty")

    # Check lengths match
    if len(signal) != len(time):
        raise ValueError(
            f"signal and time must have same length, "
            f"got {len(signal)} and {len(time)}"
        )


def time_array_from_sample_rate(n_samples: int, sample_rate: float) -> np.ndarray:
    """
    Generate time array from number of samples and sample rate.

    Parameters
    ----------
    n_samples : int
        Number of samples in the signal.
    sample_rate : float
        Sample rate in Hz.

    Returns
    -------
    np.ndarray
        Time array starting at 0 with spacing of 1/sample_rate.

    Raises
    ------
    ValueError
        If n_samples <= 0 or sample_rate <= 0.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    return np.arange(n_samples) / sample_rate
