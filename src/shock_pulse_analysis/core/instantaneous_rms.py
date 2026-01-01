"""
Instantaneous RMS computation module.

This module provides functions for computing the instantaneous root-mean-square
(RMS) of shock signals as specified in MIL-STD-810H Annex B Section 3.2.

The instantaneous RMS provides useful information that may not be apparent from
examining the amplitude time history directly. It is essential for:
    - Establishing shock time intervals
    - Identifying peak amplitude (A_pk)
    - Computing signal-to-noise ratio
    - Determining shock termination points

Definition per MIL-STD-810H:
    a_irms(t) = sqrt(a²(t)) for 0 ≤ t ≤ T

Note: DC offset must be removed before computing instantaneous RMS.

Functions:
    compute_instantaneous_rms: Compute point-by-point RMS.
    find_peak_irms: Find peak instantaneous RMS value.
    compute_irms_db: Convert instantaneous RMS to dB.
    identify_shock_region_from_irms: Find shock boundaries from RMS.
"""

from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt


def compute_instantaneous_rms(
    signal: npt.NDArray[np.floating[Any]],
    remove_dc: bool = True,
) -> npt.NDArray[np.floating[Any]]:
    """Compute instantaneous RMS of a signal.

    Per MIL-STD-810H Annex B Section 3.2: The instantaneous RMS is defined as:
        a_irms(t) = sqrt(a²(t))

    This is computed point-by-point. DC offset should be removed prior to
    computation.

    Note: It is NOT recommended to smooth the instantaneous RMS values through
    short-time-averaging due to the need to balance normalized random error
    with normalized bias error.

    Args:
        signal: Input signal array.
        remove_dc: If True, remove DC offset before computation (default True).

    Returns:
        Array of instantaneous RMS values, same length as input.

    Example:
        >>> irms = compute_instantaneous_rms(acceleration)
        >>> peak_amplitude = np.max(irms)
    """
    # Validate input
    if signal.size == 0:
        raise ValueError("Signal cannot be empty")

    # Remove DC offset if requested (recommended per MIL-STD-810H)
    if remove_dc:
        signal = signal - np.mean(signal)

    # Per MIL-STD-810H: a_irms(t) = sqrt(a²(t)) = |a(t)|
    # Computed point-by-point, no smoothing
    irms = np.abs(signal)

    return irms


def find_peak_irms(
    irms_signal: npt.NDArray[np.floating[Any]],
    sample_rate: Optional[float] = None,
) -> Tuple[float, int, Optional[float]]:
    """Find the peak instantaneous RMS value (A_pk).

    Per MIL-STD-810H: A_pk is the maximum computed instantaneous RMS value.
    This value must be validated to ensure it is not an "instrumentation
    noise spike."

    Args:
        irms_signal: Instantaneous RMS signal array.
        sample_rate: Optional sample rate to return time of peak.

    Returns:
        Tuple of (peak_value, peak_index, peak_time) where peak_time is
        None if sample_rate not provided.

    Example:
        >>> peak, idx, time = find_peak_irms(irms, sample_rate=102400)
        >>> print(f"Peak: {peak:.2f} G at t={time:.4f} s")
    """
    # Validate input
    if irms_signal.size == 0:
        raise ValueError("Signal cannot be empty")

    # Find peak value and index
    peak_idx = int(np.argmax(irms_signal))
    peak_value = float(irms_signal[peak_idx])

    # Compute time if sample rate provided
    peak_time: Optional[float] = None
    if sample_rate is not None:
        peak_time = peak_idx / sample_rate

    return peak_value, peak_idx, peak_time


def compute_irms_db(
    irms_signal: npt.NDArray[np.floating[Any]],
    reference: float = 1.0,
) -> npt.NDArray[np.floating[Any]]:
    """Convert instantaneous RMS to decibels.

    Per MIL-STD-810H Annex B Figure 516.8B-3: The dB display shows no negative
    values. Typical signals approach 40 dB while noise floor is on the order
    of 3 dB (SNR ~37 dB).

    Args:
        irms_signal: Instantaneous RMS signal array.
        reference: Reference value for dB calculation (default 1.0).

    Returns:
        Array of dB values. Values ≤ 0 are clipped to small positive number
        before log conversion.

    Example:
        >>> irms_db = compute_irms_db(irms, reference=1.0)  # ref=1 grms
        >>> print(f"Signal: {np.max(irms_db):.1f} dB")
    """
    # Clip small values to avoid -inf in log
    # Use a small floor relative to reference
    min_value = reference * 1e-10
    irms_clipped = np.maximum(irms_signal, min_value)

    # Convert to dB: 20 * log10(value / reference)
    irms_db = 20.0 * np.log10(irms_clipped / reference)

    return irms_db


def identify_shock_region_from_irms(
    irms_signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    threshold_db: float = -20.0,
    min_duration: Optional[float] = None,
) -> Tuple[int, int]:
    """Identify shock region boundaries from instantaneous RMS.

    Per MIL-STD-810H Annex B Section 3.2: For well-behaved shocks, examine
    times t where a_irms(t) is at least 20 dB (preferably 40 dB) below the
    peak, and select zero-crossings for defining T_e boundaries.

    Args:
        irms_signal: Instantaneous RMS signal array.
        sample_rate: Sample rate in Hz.
        threshold_db: dB below peak to define boundaries (default -20 dB).
        min_duration: Minimum expected shock duration for validation.

    Returns:
        Tuple of (start_idx, end_idx) defining the shock region.

    Example:
        >>> start, end = identify_shock_region_from_irms(
        ...     irms, fs, threshold_db=-20
        ... )
        >>> shock_duration = (end - start) / fs
    """
    # Validate input
    if irms_signal.size == 0:
        raise ValueError("Signal cannot be empty")

    # Find peak value
    peak_value = np.max(irms_signal)

    # Convert threshold from dB to linear
    # threshold_db is negative (e.g., -20 dB means 10^(-20/20) = 0.1 of peak)
    threshold_linear = peak_value * (10.0 ** (threshold_db / 20.0))

    # Find indices where signal exceeds threshold
    above_threshold = irms_signal >= threshold_linear

    # Find first and last index above threshold
    indices_above = np.where(above_threshold)[0]

    if len(indices_above) == 0:
        # No signal above threshold - return full signal
        return 0, len(irms_signal) - 1

    start_idx = int(indices_above[0])
    end_idx = int(indices_above[-1])

    return start_idx, end_idx
