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
    # Validate inputs
    if signal.size == 0:
        raise ValueError("Signal cannot be empty")

    # Detection threshold: signal above this is considered "shock"
    threshold = noise_floor_level * threshold_multiplier

    # Find first sample where absolute value exceeds threshold
    above_threshold = np.abs(signal) > threshold
    shock_indices = np.where(above_threshold)[0]

    if len(shock_indices) == 0:
        raise ValueError("No shock onset detected in signal")

    first_above_idx = shock_indices[0]

    # Handle case where shock starts immediately (no pre-shock region)
    if first_above_idx == 0:
        return 0.0, 0

    # Find the zero crossing just before the first above-threshold sample
    # Look backwards from first_above_idx to find where signal crosses zero
    # The zero crossing is the last sign change before the large excursion

    # Search region: from start to first_above_idx
    pre_shock_region = signal[:first_above_idx + 1]

    # Find sign changes (zero crossings) in the pre-shock region
    # A sign change occurs where sign[i] != sign[i+1]
    signs = np.sign(pre_shock_region)
    # Handle exact zeros as positive for continuity
    signs[signs == 0] = 1
    sign_changes = np.where(np.diff(signs) != 0)[0]

    if len(sign_changes) > 0:
        # Get the last zero crossing before the first above-threshold sample
        # sign_changes gives indices where the change happens (between i and i+1)
        # We want the index after the crossing (the zero crossing point)
        last_crossing = sign_changes[-1] + 1
        t_pre_end_idx = last_crossing
    else:
        # No zero crossing found - use first above threshold
        t_pre_end_idx = first_above_idx

    # Calculate T_pre duration
    t_pre_duration = t_pre_end_idx / sample_rate

    return t_pre_duration, int(t_pre_end_idx)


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
    # Get shock region (from t_pre_idx to end)
    shock_region = signal[t_pre_idx:]

    if shock_region.size == 0:
        return 0.0, t_pre_idx

    # Compute instantaneous RMS (|a(t)|) per MIL-STD-810H
    irms = np.abs(shock_region)

    # Find peak amplitude (A_pk)
    peak_irms = np.max(irms)
    if peak_irms == 0:
        return 0.0, t_pre_idx

    # Compute termination threshold from decay_db
    # decay_db is negative (e.g., -20 means 10% of peak)
    decay_factor = 10 ** (decay_db / 20)
    termination_threshold = peak_irms * decay_factor

    # Also consider noise floor as minimum threshold
    # Termination is the larger of the decay-based threshold and noise floor
    effective_threshold = max(termination_threshold, noise_floor_level)

    # Find the last sample where irms exceeds the threshold
    above_threshold = irms > effective_threshold
    above_indices = np.where(above_threshold)[0]

    if len(above_indices) == 0:
        # Signal never exceeds threshold - return minimal duration
        return 0.0, t_pre_idx

    # Termination is just after the last sample above threshold
    last_above_idx = above_indices[-1]
    t_e_end_idx = t_pre_idx + last_above_idx + 1  # +1 for next sample

    # Clamp to signal length
    t_e_end_idx = min(t_e_end_idx, len(signal) - 1)

    # Calculate T_e duration
    t_e_duration = (t_e_end_idx - t_pre_idx) / sample_rate

    return t_e_duration, int(t_e_end_idx)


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
    # Extract shock region (T_e interval)
    shock_region = signal[t_pre_idx:t_e_idx]

    if shock_region.size == 0:
        return 0.0, t_pre_idx, t_pre_idx, 0.0

    # Compute instantaneous RMS (|a(t)|) per MIL-STD-810H
    irms = np.abs(shock_region)

    # Find peak amplitude (A_pk)
    peak_amplitude = np.max(irms)

    if peak_amplitude == 0:
        return 0.0, t_pre_idx, t_pre_idx, 0.0

    # Compute threshold: |A_pk| / CF
    threshold = peak_amplitude / crest_factor

    # Find samples where |signal| exceeds threshold
    above_threshold = irms > threshold
    above_indices = np.where(above_threshold)[0]

    if len(above_indices) == 0:
        # No samples above threshold - return zero duration
        # This can happen if CF is very low (close to 1)
        return 0.0, t_pre_idx, t_pre_idx, threshold

    # T_E is the minimum contiguous interval containing ALL above-threshold
    # samples. This is simply from the first to the last above-threshold index.
    first_above = above_indices[0]
    last_above = above_indices[-1]

    # Convert to absolute indices
    t_E_start_idx = t_pre_idx + first_above
    t_E_end_idx = t_pre_idx + last_above + 1  # +1 for inclusive end

    # Calculate T_E duration
    t_E_duration = (t_E_end_idx - t_E_start_idx) / sample_rate

    return t_E_duration, int(t_E_start_idx), int(t_E_end_idx), float(threshold)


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
    # Get post-shock region
    post_shock_region = signal[t_e_idx:]

    if post_shock_region.size == 0:
        return 0.0

    # Compute instantaneous RMS (|a(t)|)
    irms = np.abs(post_shock_region)

    # Define "approaching noise floor" threshold
    approach_threshold = noise_floor_level * tolerance_multiplier

    # Find where signal first settles to within threshold
    # We look for the last point where signal is above threshold
    above_threshold = irms > approach_threshold
    above_indices = np.where(above_threshold)[0]

    if len(above_indices) == 0:
        # Signal is already at noise floor - T_post is full region
        # (or could be 0 depending on interpretation)
        # Per MIL-STD, we consider this as signal already at noise floor
        return len(post_shock_region) / sample_rate

    # T_post is from start of post-shock region to where it approaches noise
    # The last index above threshold + 1 is where it settles
    last_above_idx = above_indices[-1]

    # T_post duration: from t_e_idx to the last above-threshold point
    # We add 1 because we want to include the transition point
    t_post_samples = last_above_idx + 1
    t_post_duration = t_post_samples / sample_rate

    return t_post_duration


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
            - tolerance_multiplier: For T_post approach (default 1.5)

    Returns:
        ShockIntervals dataclass with all computed intervals and metadata.

    Raises:
        ValueError: If signal is invalid or intervals cannot be determined.

    Example:
        >>> intervals = compute_all_intervals(signal, sample_rate)
        >>> print(f"T_pre={intervals.t_pre:.3f}, T_e={intervals.t_e:.3f}")
        >>> print(f"T_E={intervals.t_E:.3f}, T_post={intervals.t_post:.3f}")
    """
    # Validate input
    if signal.size == 0:
        raise ValueError("Signal cannot be empty")

    # Parse config with defaults
    if config is None:
        config = {}

    threshold_multiplier = config.get("threshold_multiplier", 4.0)
    decay_db = config.get("decay_db", -20.0)
    crest_factor_override = config.get("crest_factor", None)
    num_cf_intervals = config.get("num_cf_intervals", 10)
    tolerance_multiplier = config.get("tolerance_multiplier", 1.5)

    # Step 1: Detect noise floor from initial signal segment
    # Use first 10% of signal or first 0.1s, whichever is smaller
    initial_samples = min(int(0.1 * sample_rate), len(signal) // 10)
    if initial_samples < 10:
        initial_samples = min(100, len(signal))

    initial_segment = signal[:initial_samples]
    # Noise floor is estimated as RMS of initial segment
    noise_floor_level = float(np.sqrt(np.mean(initial_segment**2)))

    # Ensure noise floor is not zero
    if noise_floor_level == 0:
        noise_floor_level = float(np.std(signal)) / 100  # Small fallback

    # Step 2: Identify T_pre (pre-shock duration)
    t_pre, t_pre_idx = identify_t_pre(
        signal, sample_rate, noise_floor_level, threshold_multiplier
    )

    # Step 3: Identify T_e (shock duration)
    t_e, t_e_idx = identify_t_e(
        signal, sample_rate, t_pre_idx, noise_floor_level, decay_db
    )

    # Get shock region for further analysis
    shock_region = signal[t_pre_idx:t_e_idx]

    # Find peak amplitude and index
    if shock_region.size > 0:
        irms_shock = np.abs(shock_region)
        peak_amplitude = float(np.max(irms_shock))
        peak_local_idx = int(np.argmax(irms_shock))
        peak_idx = t_pre_idx + peak_local_idx
    else:
        peak_amplitude = 0.0
        peak_idx = t_pre_idx

    # Step 4: Compute crest factor (or use override)
    if crest_factor_override is not None:
        crest_factor = float(crest_factor_override)
    else:
        # Compute max crest factor over T_e/10 intervals per MIL-STD
        if shock_region.size > num_cf_intervals:
            t_e_duration = t_e  # Already computed
            try:
                from shock_pulse_analysis.core.crest_factor import (
                    compute_maximum_crest_factor,
                )

                crest_factor, _ = compute_maximum_crest_factor(
                    shock_region, sample_rate, t_e_duration, num_cf_intervals
                )
            except (ImportError, ValueError):
                # Fallback to default CF=3
                crest_factor = 3.0
        else:
            # Signal too short, use default
            crest_factor = 3.0

    # Step 5: Identify T_E (energy concentration duration)
    t_E, t_E_start_idx, t_E_end_idx, _ = identify_t_E(
        signal, sample_rate, t_pre_idx, t_e_idx, crest_factor
    )

    # Step 6: Identify T_post (post-shock duration)
    t_post = identify_t_post(
        signal, sample_rate, t_e_idx, noise_floor_level, tolerance_multiplier
    )

    # Create and return ShockIntervals
    return ShockIntervals(
        t_pre=t_pre,
        t_e=t_e,
        t_E=t_E,
        t_post=t_post,
        t_pre_idx=t_pre_idx,
        t_e_idx=t_e_idx,
        t_E_start_idx=t_E_start_idx,
        t_E_end_idx=t_E_end_idx,
        crest_factor=crest_factor,
        peak_amplitude=peak_amplitude,
        peak_idx=peak_idx,
    )
