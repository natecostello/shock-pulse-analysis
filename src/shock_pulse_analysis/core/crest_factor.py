"""
Crest factor calculation for shock pulse analysis.

This module provides functions to compute the crest factor of a shock pulse,
which is used to determine the energy concentration interval T_E.
"""

from __future__ import annotations

import numpy as np


def compute_crest_factor(
    signal: np.ndarray,
    time: np.ndarray,
    t_e: tuple[float, float] | None = None,
    n_intervals: int = 10,
) -> float:
    """
    Compute maximum crest factor (CF) over analysis interval.

    The crest factor CF = A_pk / RMS is computed in small intervals,
    and the maximum value across all intervals is returned.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.
    t_e : tuple[float, float] | None, optional
        Analysis interval (start_time, end_time) in seconds.
        If None, the full signal is analyzed.
    n_intervals : int, optional
        Number of intervals to divide the analysis region into.
        Default is 10 (per MIL-STD-810H guidance of T_e/10).

    Returns
    -------
    float
        Maximum crest factor CF = A_pk / RMS.

    Raises
    ------
    ValueError
        If signal and time arrays have different lengths or are empty.
        If t_e interval is invalid (end <= start).

    Notes
    -----
    Per MIL-STD-810H Method 516.8:
    - "The crest factor CF = A_pk / RMS, associated with the single shock..."
      (§1.3.2)
    - "The crest factor is computed in small intervals over the duration T_e
      (e.g., T_e/10), and the maximum crest factor computed on the individual
      intervals is defined as CF." (§1.3.2)
    - "In the event T_E is not provided, the test operator should assume
      the CF to be 3." (default fallback)
    - Example from standard: CF ≈ 5 for the example shock.
    """
    # Input validation
    signal = np.asarray(signal)
    time = np.asarray(time)

    if signal.size == 0 or time.size == 0:
        raise ValueError("Signal and time arrays must not be empty.")

    if signal.shape != time.shape:
        raise ValueError(
            f"Signal and time must have the same shape. "
            f"Got signal: {signal.shape}, time: {time.shape}"
        )

    # Handle t_e bounds
    if t_e is None:
        t_start, t_end = time[0], time[-1]
    else:
        t_start, t_end = t_e
        if t_end <= t_start:
            raise ValueError(
                f"t_e interval end must be greater than start. "
                f"Got t_e=({t_start}, {t_end})"
            )

    # Extract signal within t_e bounds
    mask = (time >= t_start) & (time <= t_end)
    signal_segment = signal[mask]
    time_segment = time[mask]

    if signal_segment.size == 0:
        raise ValueError(f"No data points within t_e interval ({t_start}, {t_end}).")

    # Compute crest factor in each interval
    duration = t_end - t_start
    interval_duration = duration / n_intervals

    crest_factors = []
    for i in range(n_intervals):
        interval_start = t_start + i * interval_duration
        interval_end = interval_start + interval_duration

        interval_mask = (time_segment >= interval_start) & (
            time_segment < interval_end
            if i < n_intervals - 1
            else time_segment <= interval_end
        )
        interval_signal = signal_segment[interval_mask]

        if interval_signal.size == 0:
            continue

        peak = np.max(np.abs(interval_signal))
        rms = np.sqrt(np.mean(interval_signal**2))

        if rms > 0:
            cf = peak / rms
            crest_factors.append(cf)

    if not crest_factors:
        # Fallback: compute CF over entire segment
        peak = np.max(np.abs(signal_segment))
        rms = np.sqrt(np.mean(signal_segment**2))
        if rms > 0:
            return float(peak / rms)
        return 3.0  # Default per MIL-STD-810H

    return float(max(crest_factors))
