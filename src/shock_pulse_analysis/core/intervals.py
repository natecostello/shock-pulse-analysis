"""
Time interval identification for shock pulse analysis.

This module provides functions to identify the key time intervals
(T_pre, T_e, T_E, T_post) from shock pulse time series data.
"""

from __future__ import annotations

import numpy as np


def _find_zero_crossing_backward(signal: np.ndarray, start_idx: int) -> int:
    """
    Search backward from start_idx to find the nearest zero-crossing.

    Parameters
    ----------
    signal : np.ndarray
        The signal array.
    start_idx : int
        Index to start searching backward from.

    Returns
    -------
    int
        Index of the sample just after the zero-crossing, or start_idx if none found.
    """
    for i in range(start_idx - 1, -1, -1):
        if signal[i] * signal[i + 1] <= 0:
            return i + 1
    return start_idx


def _find_zero_crossing_forward(signal: np.ndarray, start_idx: int) -> int:
    """
    Search forward from start_idx to find the nearest zero-crossing.

    Parameters
    ----------
    signal : np.ndarray
        The signal array.
    start_idx : int
        Index to start searching forward from.

    Returns
    -------
    int
        Index of the sample just after the zero-crossing, or start_idx if none found.
    """
    for i in range(start_idx, len(signal) - 1):
        if signal[i] * signal[i + 1] <= 0:
            return i + 1
    return start_idx


def find_t_pre(
    signal: np.ndarray,
    time: np.ndarray,
    noise_rms: float,
) -> tuple[float, float]:
    """
    Find the pre-shock interval where signal is at noise floor level.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.
    noise_rms : float
        RMS amplitude of the noise floor.

    Returns
    -------
    tuple[float, float]
        (start_time, end_time) in seconds.

    Notes
    -----
    Per MIL-STD-810H:
    - "The first time interval T_pre is usually well defined and occurs prior
      to the shock where the measurement represents the measurement system
      noise floor." (§1.3)
    - Example from standard: T_pre = 0 → 0.617 sec
    """
    signal = np.asarray(signal)
    time = np.asarray(time)

    if signal.size == 0 or time.size == 0:
        raise ValueError("Signal and time arrays must not be empty.")

    if signal.shape != time.shape:
        raise ValueError("Signal and time must have the same shape.")

    # T_pre starts at beginning of signal
    t_pre_start = float(time[0])

    # Find shock onset using same logic as find_t_e
    # Use 5-sigma threshold to detect shock onset
    threshold = noise_rms * 5
    irms = np.abs(signal)

    # Find first index where IRMS exceeds onset threshold
    above_threshold = irms > threshold
    if np.any(above_threshold):
        first_above = np.where(above_threshold)[0][0]

        # Walk backwards to find the zero crossing before this point
        # Per MIL-STD-810H, T_e starts at the zero-crossing
        zero_crossing_idx = _find_zero_crossing_backward(signal, first_above)

        t_pre_end = float(time[zero_crossing_idx])
        return (t_pre_start, t_pre_end)

    # If no shock detected, T_pre is the whole signal
    return (t_pre_start, float(time[-1]))


def find_t_e(
    signal: np.ndarray,
    time: np.ndarray,
    irms: np.ndarray,
    noise_rms: float,
) -> tuple[float, float]:
    """
    Find the shock duration interval T_e.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.
    irms : np.ndarray
        Instantaneous RMS values.
    noise_rms : float
        RMS amplitude of the noise floor.

    Returns
    -------
    tuple[float, float]
        (start_time, end_time) in seconds.

    Notes
    -----
    Per MIL-STD-810H:
    - "T_e is termed the shock duration and is defined as the duration from
      the zero crossing for the first measurement acceleration 'above the
      instrumentation noise floor' until the perceived 'termination' of the
      shock." (§1.3)
    - For termination: use the **last time** irms drops to -20dB (or -40dB)
      below peak, then find zero-crossing of original signal near that region.
    - Example from standard: T_e = 0.617 → 1.56 sec (duration = 0.943 sec)
    """
    signal = np.asarray(signal)
    time = np.asarray(time)
    irms = np.asarray(irms)

    if signal.size == 0 or time.size == 0:
        raise ValueError("Signal and time arrays must not be empty.")

    if signal.shape != time.shape:
        raise ValueError("Signal and time must have the same shape.")

    if irms.shape != signal.shape:
        raise ValueError("IRMS must have the same shape as signal.")

    # Find peak IRMS
    peak_irms = np.max(irms)

    # Threshold for shock onset: signal above noise floor
    onset_threshold = noise_rms * 5

    # Find T_e start: first time IRMS exceeds onset threshold
    above_threshold = irms > onset_threshold
    if not np.any(above_threshold):
        # No shock detected
        return (float(time[0]), float(time[-1]))

    first_above = np.where(above_threshold)[0][0]

    # Walk backwards to find the zero crossing before this point
    # Per MIL-STD-810H, T_e starts at the zero-crossing
    zero_crossing_idx = _find_zero_crossing_backward(signal, first_above)

    t_e_start = float(time[zero_crossing_idx])

    # Find T_e end: last time IRMS is above -20dB threshold
    # -20 dB = 10^(-20/20) = 0.1 of peak
    threshold_20db = peak_irms * 0.1

    above_20db = irms > threshold_20db
    if np.any(above_20db):
        last_above_20db = np.where(above_20db)[0][-1]

        # Walk forward to find the zero crossing after this point
        # Per MIL-STD-810H, T_e ends at the zero-crossing
        zero_crossing_idx = _find_zero_crossing_forward(signal, last_above_20db)

        t_e_end = float(time[zero_crossing_idx])
    else:
        t_e_end = float(time[-1])

    return (t_e_start, t_e_end)


def find_t_E(
    signal: np.ndarray,
    time: np.ndarray,
    t_e: tuple[float, float],
    crest_factor: float,
) -> tuple[float, float]:
    """
    Find the energy concentration interval T_E within T_e.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.
    t_e : tuple[float, float]
        Shock duration interval (start_time, end_time) in seconds.
    crest_factor : float
        Maximum crest factor CF = A_pk / RMS.

    Returns
    -------
    tuple[float, float]
        (start_time, end_time) in seconds.

    Notes
    -----
    Per MIL-STD-810H:
    - "T_E represents a 'concentration of energy' duration." (§1.3.2)
    - "T_E is defined as the minimum length of time that contains any time
      history magnitudes exceeding in absolute value A_pk / CF." (§1.3)
    - "T_E is identified by the interval between the first occurrence of
      A_pk/CF and the last occurrence of A_pk/CF." (§1.3.3)
    - Example from standard: T_E ≈ 0.230 sec (0.625 → 0.860 sec)
    """
    signal = np.asarray(signal)
    time = np.asarray(time)

    # Get mask for t_e interval
    t_e_mask = (time >= t_e[0]) & (time <= t_e[1])
    signal_in_te = signal[t_e_mask]
    time_in_te = time[t_e_mask]

    if len(signal_in_te) == 0:
        # No data in t_e interval, return t_e itself
        return t_e

    # Compute A_pk within t_e
    a_pk = np.max(np.abs(signal_in_te))

    # Compute threshold = A_pk / CF
    threshold = a_pk / crest_factor

    # Find indices where |signal| exceeds threshold within t_e
    above_threshold = np.abs(signal_in_te) > threshold

    if not np.any(above_threshold):
        # No points exceed threshold, return t_e center point as degenerate interval
        t_center = (t_e[0] + t_e[1]) / 2
        return (t_center, t_center)

    # Find first and last indices above threshold
    # Per MIL-STD-810H: "T_E is identified by the interval between the first
    # occurrence of A_pk/CF and the last occurrence of A_pk/CF"
    indices_above = np.where(above_threshold)[0]
    first_idx = indices_above[0]
    last_idx = indices_above[-1]

    t_E_start = float(time_in_te[first_idx])
    t_E_end = float(time_in_te[last_idx])

    return (t_E_start, t_E_end)


def find_t_post(
    signal: np.ndarray,
    time: np.ndarray,
    t_e: tuple[float, float],
    noise_rms: float,
) -> tuple[float, float]:
    """
    Find the post-shock interval from shock termination toward noise floor.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.
    t_e : tuple[float, float]
        Shock duration interval (start_time, end_time) in seconds.
    noise_rms : float
        RMS amplitude of the noise floor.

    Returns
    -------
    tuple[float, float]
        (start_time, end_time) in seconds.

    Notes
    -----
    Per MIL-STD-810H:
    - "The third time interval T_post is the time from the 'termination' of
      the shock until the measurement signal approaches or reaches levels of
      the measurement system noise floor." (§1.3)
    - "In general, shocks over reasonable characterization/identification
      times seldom decay to the levels of the pre-shock noise floor." (§1.3)
    - "Almost assuredly, post-shock instantaneous rms is greater than the
      pre-shock instantaneous rms." (§3.2, Annex B)
    """
    signal = np.asarray(signal)
    time = np.asarray(time)

    # T_post starts at end of T_e
    t_post_start = t_e[1]

    # T_post ends at the end of the recording
    # Per MIL-STD-810H: post-shock rarely decays to pre-shock noise floor
    # So we simply use the end of the signal
    t_post_end = float(time[-1])

    return (t_post_start, t_post_end)


def analyze_shock(signal: np.ndarray, time: np.ndarray) -> dict:
    """
    Convenience wrapper that computes all shock features.

    This function calls all individual analysis functions in sequence
    and returns a complete results dictionary.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.

    Returns
    -------
    dict
        Dictionary containing:
        - 'noise_floor_rms': float - RMS of pre-shock noise
        - 't_pre': tuple[float, float] - Pre-shock interval
        - 't_e': tuple[float, float] - Shock duration interval
        - 't_E': tuple[float, float] - Energy concentration interval
        - 't_post': tuple[float, float] - Post-shock interval
        - 'crest_factor': float - Maximum crest factor
        - 'peak_amplitude': float - A_pk (measurement units)
        - 'peak_time': float - Time of peak amplitude (seconds)
    """
    signal = np.asarray(signal)
    time = np.asarray(time)

    # Import dependencies here to avoid circular imports
    from shock_pulse_analysis.core.crest_factor import compute_crest_factor
    from shock_pulse_analysis.core.irms import compute_irms
    from shock_pulse_analysis.core.noise_floor import detect_noise_floor

    # Step 1: Detect noise floor
    noise_rms = detect_noise_floor(signal, time)

    # Step 2: Compute IRMS
    irms = compute_irms(signal, time)

    # Step 3: Find T_e (shock duration)
    t_e = find_t_e(signal, time, irms, noise_rms)

    # Step 4: Compute crest factor over T_e
    crest_factor = compute_crest_factor(signal, time, t_e)

    # Step 5: Find T_E (energy concentration)
    t_E = find_t_E(signal, time, t_e, crest_factor)

    # Step 6: Find T_pre (pre-shock interval)
    t_pre = find_t_pre(signal, time, noise_rms)

    # Step 7: Find T_post (post-shock interval)
    t_post = find_t_post(signal, time, t_e, noise_rms)

    # Step 8: Find peak amplitude and time
    peak_idx = np.argmax(np.abs(signal))
    peak_amplitude = float(np.abs(signal[peak_idx]))
    peak_time = float(time[peak_idx])

    return {
        "noise_floor_rms": noise_rms,
        "t_pre": t_pre,
        "t_e": t_e,
        "t_E": t_E,
        "t_post": t_post,
        "crest_factor": crest_factor,
        "peak_amplitude": peak_amplitude,
        "peak_time": peak_time,
    }
