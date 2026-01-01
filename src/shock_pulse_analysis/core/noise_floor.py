"""
Noise floor detection and characterization module.

This module provides functions for detecting and characterizing the measurement
system noise floor in shock pulse data, as specified in MIL-STD-810H Annex A.

The noise floor is critical for:
    - Establishing SNR requirements (≥60 dB voltage-based)
    - Identifying the start of the shock (T_pre boundary)
    - Validating measurement system integrity

Functions:
    detect_noise_floor: Detect noise floor level from signal segment.
    compute_snr: Calculate signal-to-noise ratio in dB.
    validate_noise_floor: Compare pre-shock and post-shock noise floors.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt


def detect_noise_floor(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    method: str = "rms",
    window_size: Optional[int] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Detect the noise floor level from a signal segment.

    This function analyzes a signal segment (typically pre-shock) to determine
    the measurement system noise floor level using various statistical methods.

    Per MIL-STD-810H: The measurement system noise floor should be
    characterized by low amplitude stationary random behavior without
    periodic components.

    Args:
        signal: Signal segment to analyze (should be pre-shock noise region).
        sample_rate: Sample rate in Hz.
        method: Detection method - 'rms', 'std', or 'percentile'.
        window_size: Optional window size for windowed analysis.

    Returns:
        Tuple of (noise_floor_level, statistics_dict) where statistics_dict
        contains additional information like mean, std, percentiles.

    Raises:
        ValueError: If signal is empty or method is invalid.

    Example:
        >>> pre_shock = signal[:int(0.5 * sample_rate)]  # First 0.5 seconds
        >>> noise_level, stats = detect_noise_floor(pre_shock, sample_rate)
        >>> print(f"Noise floor: {noise_level:.4f}")
    """
    # Validate inputs
    if signal.size == 0:
        raise ValueError("Signal cannot be empty")

    valid_methods = ("rms", "std", "percentile")
    if method not in valid_methods:
        raise ValueError(
            f"Invalid method '{method}'. Must be one of {valid_methods}"
        )

    # Compute statistics
    signal_mean = float(np.mean(signal))
    signal_std = float(np.std(signal))
    signal_rms = float(np.sqrt(np.mean(signal**2)))

    # Compute percentiles for statistics
    percentile_values = np.percentile(signal, [5, 25, 50, 75, 95])

    # Compute noise floor based on method
    if method == "rms":
        # RMS of zero-mean signal (equivalent to std for zero-mean)
        signal_zero_mean = signal - signal_mean
        noise_floor_level = float(np.sqrt(np.mean(signal_zero_mean**2)))
    elif method == "std":
        noise_floor_level = signal_std
    elif method == "percentile":
        # Use interquartile range scaled to approximate std for Gaussian
        q75, q25 = percentile_values[3], percentile_values[1]
        iqr = q75 - q25
        # For Gaussian: IQR ≈ 1.35 * std
        noise_floor_level = float(iqr / 1.35)

    # Build statistics dictionary
    stats: Dict[str, Any] = {
        "mean": signal_mean,
        "std": signal_std,
        "rms": signal_rms,
        "min": float(np.min(signal)),
        "max": float(np.max(signal)),
        "n_samples": len(signal),
        "duration_s": len(signal) / sample_rate,
        "method": method,
        "percentiles": {
            "p5": float(percentile_values[0]),
            "p25": float(percentile_values[1]),
            "p50": float(percentile_values[2]),
            "p75": float(percentile_values[3]),
            "p95": float(percentile_values[4]),
        },
    }

    return noise_floor_level, stats


def compute_snr(
    signal: npt.NDArray[np.floating[Any]],
    noise_floor_level: float,
    full_scale: Optional[float] = None,
) -> float:
    """Calculate signal-to-noise ratio in dB.

    Per MIL-STD-810H Section 1.1: The voltage-based SNR must be ≥60 dB:
        SNR = 20 * log10(V_FullScale / V_NoiseFloor)

    Args:
        signal: Signal array to analyze.
        noise_floor_level: Measured noise floor level.
        full_scale: Optional full scale value. If None, uses signal peak.

    Returns:
        SNR value in dB.

    Raises:
        ValueError: If noise_floor_level is zero or negative.

    Example:
        >>> snr = compute_snr(shock_signal, noise_level)
        >>> print(f"SNR: {snr:.1f} dB")
        >>> assert snr >= 60, "SNR requirement not met"
    """
    # Validate inputs
    if noise_floor_level <= 0:
        raise ValueError("noise_floor_level must be positive")

    # Determine full scale value
    if full_scale is None:
        full_scale = float(np.max(np.abs(signal)))

    # Compute SNR in dB (voltage-based: 20*log10)
    snr_db = 20.0 * np.log10(full_scale / noise_floor_level)

    return float(snr_db)


def validate_noise_floor(
    pre_shock_signal: npt.NDArray[np.floating[Any]],
    post_shock_signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    tolerance_db: float = 3.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Validate and compare pre-shock and post-shock noise floors.

    Per MIL-STD-810H Annex B: The post-shock noise floor is typically higher
    than the pre-shock noise floor due to boundary condition changes. Excessive
    differences or non-Gaussian behavior in the post-shock noise floor may
    indicate degraded instrumentation.

    Args:
        pre_shock_signal: Signal segment from pre-shock region.
        post_shock_signal: Signal segment from post-shock region.
        sample_rate: Sample rate in Hz.
        tolerance_db: Acceptable difference in dB between noise floors.

    Returns:
        Tuple of (validation_passed, details_dict) where details_dict contains
        pre_noise_floor, post_noise_floor, difference_db, and warnings.

    Example:
        >>> valid, details = validate_noise_floor(pre, post, sample_rate)
        >>> if not valid:
        ...     print(f"Warning: {details['warnings']}")
    """
    warnings_list: List[str] = []

    # Compute noise floors for both regions
    # detect_noise_floor returns (level, details) tuple
    pre_noise_floor, _ = detect_noise_floor(
        pre_shock_signal, sample_rate, method="rms"
    )
    post_noise_floor, _ = detect_noise_floor(
        post_shock_signal, sample_rate, method="rms"
    )

    # Compute difference in dB
    # Use 20*log10 for voltage/amplitude ratio
    if pre_noise_floor > 0 and post_noise_floor > 0:
        difference_db = 20.0 * np.log10(post_noise_floor / pre_noise_floor)
    else:
        # Handle edge case of zero noise floor
        difference_db = 0.0
        warnings_list.append("Zero noise floor detected")

    # Check if within tolerance
    validation_passed = abs(difference_db) <= tolerance_db

    if not validation_passed:
        warnings_list.append(
            f"Noise floor difference ({difference_db:.2f} dB) exceeds "
            f"tolerance ({tolerance_db:.2f} dB)"
        )

    details: Dict[str, Any] = {
        "pre_noise_floor": pre_noise_floor,
        "post_noise_floor": post_noise_floor,
        "difference_db": difference_db,
        "tolerance_db": tolerance_db,
        "warnings": warnings_list,
    }

    return validation_passed, details
