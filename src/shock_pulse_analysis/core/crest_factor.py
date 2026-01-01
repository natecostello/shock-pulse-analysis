"""
Crest factor computation module.

This module provides functions for computing the crest factor of shock signals
as specified in MIL-STD-810H Method 516.8 Annex A Section 1.3.2.

The crest factor (CF) is defined as:
    CF = A_pk / RMS

where A_pk is the peak amplitude and RMS is the root-mean-square value.

The crest factor is used to determine the energy concentration duration (T_E)
as the minimum time containing amplitudes exceeding |A_pk| / CF.

Per MIL-STD-810H: The crest factor should be computed in small intervals over
the duration T_e (e.g., T_e/10), and the "maximum crest factor" computed on
the individual intervals is defined as CF.

Functions:
    compute_crest_factor: Compute crest factor over signal or windows.
    compute_maximum_crest_factor: Compute max CF over T_e intervals.
    compute_energy_threshold: Calculate |A_pk| / CF threshold for T_E.
"""

from typing import Any, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt


def compute_crest_factor(
    signal: npt.NDArray[np.floating[Any]],
    window_size: Optional[int] = None,
) -> Union[float, npt.NDArray[np.floating[Any]]]:
    """Compute the crest factor of a signal.

    The crest factor is defined as:
        CF = A_pk / RMS = max(|signal|) / sqrt(mean(signal²))

    If window_size is provided, computes CF in windows and returns an array.
    Otherwise, computes a single CF value for the entire signal.

    Args:
        signal: Input signal array.
        window_size: Optional window size for windowed computation.

    Returns:
        Single CF value (float) if no window_size, or array of CF values.

    Raises:
        ValueError: If signal is empty or RMS is zero.

    Example:
        >>> # Entire signal
        >>> cf = compute_crest_factor(shock_segment)
        >>> print(f"Crest factor: {cf:.2f}")
        >>>
        >>> # Windowed
        >>> cf_array = compute_crest_factor(shock_segment, window_size=1000)
    """
    # Validate input
    if signal.size == 0:
        raise ValueError("Signal cannot be empty")

    if window_size is None:
        # Compute single CF for entire signal
        peak = np.max(np.abs(signal))
        rms = np.sqrt(np.mean(signal**2))

        if rms == 0:
            raise ValueError("Signal RMS is zero, cannot compute crest factor")

        return float(peak / rms)
    else:
        # Compute windowed CF
        n_windows = len(signal) // window_size
        if n_windows == 0:
            raise ValueError("Signal too short for specified window size")

        cf_values = []
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            window = signal[start:end]

            peak = np.max(np.abs(window))
            rms = np.sqrt(np.mean(window**2))

            if rms > 0:
                cf_values.append(peak / rms)
            else:
                cf_values.append(0.0)

        return np.array(cf_values)


def compute_maximum_crest_factor(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    t_e_duration: float,
    num_intervals: int = 10,
) -> Tuple[float, npt.NDArray[np.floating[Any]]]:
    """Compute maximum crest factor over T_e intervals.

    Per MIL-STD-810H Section 1.3.2: The crest factor is computed in small
    intervals over the duration T_e (e.g., T_e/10), and the "maximum crest
    factor" computed on the individual intervals is defined as CF.

    Generally, the larger the CF the greater T_E, so selection of several CFs
    and comparing T_Es is recommended.

    Args:
        signal: Signal segment over T_e duration.
        sample_rate: Sample rate in Hz.
        t_e_duration: Duration of T_e in seconds.
        num_intervals: Number of intervals (default 10 per MIL-STD).

    Returns:
        Tuple of (max_cf, cf_array) where cf_array contains CF for each
        interval.

    Example:
        >>> max_cf, all_cf = compute_maximum_crest_factor(shock, fs, t_e)
        >>> print(f"Maximum crest factor: {max_cf:.2f}")
        >>> print(f"CF range: {all_cf.min():.2f} to {all_cf.max():.2f}")
    """
    # Calculate window size for each interval
    samples_per_interval = int(len(signal) / num_intervals)

    if samples_per_interval == 0:
        raise ValueError("Signal too short for specified number of intervals")

    # Compute CF for each interval using compute_crest_factor
    cf_array = compute_crest_factor(signal, window_size=samples_per_interval)

    # Ensure we have an array (not a float)
    if isinstance(cf_array, float):
        cf_array = np.array([cf_array])

    # Find maximum CF
    max_cf = float(np.max(cf_array))

    return max_cf, cf_array


def compute_energy_threshold(
    peak_amplitude: float,
    crest_factor: float = 3.0,
) -> float:
    """Compute the energy threshold for T_E determination.

    Per MIL-STD-810H Section 1.3.2: T_E is defined as the minimum length of
    time containing amplitudes exceeding |A_pk| / CF.

    Default CF = 3 corresponds to the historical "one-third peak" criterion.

    Args:
        peak_amplitude: Peak amplitude |A_pk| (must be positive).
        crest_factor: Crest factor to use (default 3.0 per MIL-STD).

    Returns:
        Threshold value |A_pk| / CF.

    Raises:
        ValueError: If peak_amplitude ≤ 0 or crest_factor ≤ 0.

    Example:
        >>> threshold = compute_energy_threshold(
        ...     peak_amplitude=98.17, crest_factor=5.0
        ... )
        >>> print(f"Threshold: {threshold:.2f} G")  # 19.63 G
    """
    # Validate inputs
    if peak_amplitude <= 0:
        raise ValueError("Peak amplitude must be positive")
    if crest_factor <= 0:
        raise ValueError("Crest factor must be positive")

    return peak_amplitude / crest_factor
