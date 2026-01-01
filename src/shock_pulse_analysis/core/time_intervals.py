"""
Time interval identification module.

This module provides functions for identifying the key time intervals in a
shock pulse as specified in MIL-STD-810H Method 516.8 Annex A:

    - T_pre: Pre-shock duration (measurement system noise floor)
    - T_e: Shock duration (from first acceleration above noise to termination)
    - T_E: Energy concentration duration (highest energy interval within T_e)
    - T_post: Post-shock duration (from termination to noise floor approach)

Reference: MIL-STD-810H Section 1.3 and Annex B Section 3.2

Functions:
    identify_t_pre: Identify pre-shock interval.
    identify_t_e: Identify shock duration.
    identify_t_E: Identify energy concentration interval.
    identify_t_post: Identify post-shock interval.
    compute_all_intervals: Compute all intervals in one call.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt


@dataclass
class ShockIntervals:
    """Container for all shock time intervals.

    Attributes:
        t_pre: Pre-shock duration in seconds.
        t_e: Shock duration in seconds.
        t_E: Energy concentration duration in seconds.
        t_post: Post-shock duration in seconds.
        t_pre_idx: Sample index marking end of T_pre (start of shock).
        t_e_idx: Sample index marking end of T_e (end of shock).
        t_E_start_idx: Sample index marking start of T_E.
        t_E_end_idx: Sample index marking end of T_E.
        crest_factor: Computed crest factor used for T_E.
        peak_amplitude: Peak amplitude (A_pk) in signal units.
        peak_idx: Sample index of peak amplitude.
    """

    t_pre: float
    t_e: float
    t_E: float
    t_post: float
    t_pre_idx: int
    t_e_idx: int
    t_E_start_idx: int
    t_E_end_idx: int
    crest_factor: float
    peak_amplitude: float
    peak_idx: int


def identify_t_pre(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    noise_floor_level: float,
    threshold_multiplier: float = 4.0,
) -> Tuple[float, int]:
    """Identify the pre-shock interval T_pre.

    Per MIL-STD-810H Section 1.3: T_pre is the first time interval, usually
    well defined, occurring prior to the shock where the measurement represents
    the measurement system noise floor.

    The end of T_pre (start of shock) is defined as the zero crossing for the
    first measurement acceleration "above the instrumentation noise floor."

    Args:
        signal: Full signal array.
        sample_rate: Sample rate in Hz.
        noise_floor_level: Measured noise floor level.
        threshold_multiplier: Multiplier for noise floor to set detection
            threshold (typically 4-6 sigma for conservative detection).

    Returns:
        Tuple of (t_pre_duration, t_pre_end_idx) where t_pre_end_idx is the
        sample index marking the end of T_pre (start of shock).

    Raises:
        ValueError: If no shock onset detected in signal.

    Example:
        >>> t_pre, idx = identify_t_pre(signal, fs, noise_level)
        >>> print(f"Pre-shock duration: {t_pre:.3f} s (ends at sample {idx})")
    """
    # TODO: Implement T_pre identification
    raise NotImplementedError("T_pre identification not yet implemented")


def identify_t_e(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    t_pre_idx: int,
    noise_floor_level: float,
    decay_db: float = -20.0,
) -> Tuple[float, int]:
    """Identify the shock duration T_e.

    Per MIL-STD-810H Section 1.3.1: T_e is defined from the zero crossing for
    the first measurement acceleration "above the instrumentation noise floor"
    until the perceived "termination" of the shock.

    The termination is typically where the instantaneous RMS has decayed to
    at least 20 dB (preferably 40 dB) below the peak.

    Args:
        signal: Full signal array.
        sample_rate: Sample rate in Hz.
        t_pre_idx: Sample index marking start of shock (end of T_pre).
        noise_floor_level: Measured noise floor level.
        decay_db: dB below peak to define termination (default -20 dB).

    Returns:
        Tuple of (t_e_duration, t_e_end_idx) where t_e_end_idx is the sample
        index marking the end of the shock.

    Example:
        >>> t_e, end_idx = identify_t_e(signal, fs, t_pre_idx, noise_level)
        >>> print(f"Shock duration: {t_e:.3f} s")
    """
    # TODO: Implement T_e identification
    raise NotImplementedError("T_e identification not yet implemented")


def identify_t_E(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    t_pre_idx: int,
    t_e_idx: int,
    crest_factor: float = 3.0,
) -> Tuple[float, int, int, float]:
    """Identify the energy concentration duration T_E.

    Per MIL-STD-810H Section 1.3.2: T_E is the minimum length of time that
    contains any time history magnitudes exceeding |A_pk| / CF.

    If CF is not provided, the default value of 3 is used (historical one-third
    peak criterion). For more accurate results, compute CF in intervals of
    T_e/10 and use the maximum crest factor.

    Args:
        signal: Full signal array.
        sample_rate: Sample rate in Hz.
        t_pre_idx: Sample index marking start of shock.
        t_e_idx: Sample index marking end of shock.
        crest_factor: Crest factor to use (default 3.0 per MIL-STD).

    Returns:
        Tuple of (t_E_duration, t_E_start_idx, t_E_end_idx, threshold) where
        threshold is |A_pk| / CF.

    Example:
        >>> t_E, start, end, thresh = identify_t_E(signal, fs, pre_idx, e_idx)
        >>> print(f"Energy concentration: {t_E:.3f} s ({start} to {end})")
    """
    # TODO: Implement T_E identification
    raise NotImplementedError("T_E identification not yet implemented")


def identify_t_post(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    t_e_idx: int,
    noise_floor_level: float,
    tolerance_multiplier: float = 1.5,
) -> float:
    """Identify the post-shock duration T_post.

    Per MIL-STD-810H Section 1.3: T_post is the time from the "termination" of
    the shock until the measurement signal approaches or reaches levels of the
    measurement system noise floor.

    Note: Shocks seldom decay to pre-shock noise floor levels due to boundary
    condition changes from the shock.

    Args:
        signal: Full signal array.
        sample_rate: Sample rate in Hz.
        t_e_idx: Sample index marking end of shock (start of T_post).
        noise_floor_level: Measured pre-shock noise floor level.
        tolerance_multiplier: Multiplier for noise floor to define "approach"
            (default 1.5, meaning within 1.5x noise floor level).

    Returns:
        Post-shock duration T_post in seconds.

    Example:
        >>> t_post = identify_t_post(signal, fs, t_e_idx, noise_level)
        >>> print(f"Post-shock duration: {t_post:.3f} s")
    """
    # TODO: Implement T_post identification
    raise NotImplementedError("T_post identification not yet implemented")


def compute_all_intervals(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    config: Optional[Dict[str, Any]] = None,
) -> ShockIntervals:
    """Compute all shock time intervals in a single call.

    This function orchestrates the complete interval identification process:
    1. Detect noise floor from initial signal segment
    2. Identify T_pre (pre-shock duration)
    3. Identify T_e (shock duration)
    4. Compute crest factor in T_e/10 intervals
    5. Identify T_E (energy concentration duration)
    6. Identify T_post (post-shock duration)

    Args:
        signal: Full signal array.
        sample_rate: Sample rate in Hz.
        config: Optional configuration dict with keys:
            - threshold_multiplier: For T_pre detection (default 4.0)
            - decay_db: For T_e termination (default -20.0)
            - crest_factor: Override computed CF (default: compute)
            - num_cf_intervals: Intervals for CF computation (default 10)

    Returns:
        ShockIntervals dataclass with all computed intervals and metadata.

    Raises:
        ValueError: If signal is invalid or intervals cannot be determined.

    Example:
        >>> intervals = compute_all_intervals(signal, sample_rate)
        >>> print(f"T_pre={intervals.t_pre:.3f}, T_e={intervals.t_e:.3f}")
        >>> print(f"T_E={intervals.t_E:.3f}, T_post={intervals.t_post:.3f}")
    """
    # TODO: Implement complete interval computation
    raise NotImplementedError("Interval computation not yet implemented")
