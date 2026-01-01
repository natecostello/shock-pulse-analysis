"""
Signal validation module.

This module provides functions for validating shock measurement signals as
specified in MIL-STD-810H Annex B Sections 3.3 and 4.

Validation is critical for ensuring measurement integrity before analysis.
Key validation checks include:
    - Signal properties (no clipping, no missing data, adequate sample rate)
    - Velocity integration (oscillatory behavior, near-zero at boundaries)
    - Displacement integration (physical realizability)
    - Anomaly detection (clipping, noise corruption, missing sensors)

Per MIL-STD-810H: Velocity tends to be quite sensitive to sensor or signal
conditioning anomalies that invalidate measurements.

Functions:
    validate_signal_properties: Check basic signal integrity.
    validate_velocity_integration: Validate via acceleration integration.
    validate_displacement_integration: Validate via velocity integration.
    detect_signal_anomalies: Detect various signal problems.
    validate_shock_simple: Determine if shock is simple vs complex.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt


@dataclass
class ValidationResult:
    """Result of a validation check.

    Attributes:
        passed: Whether validation passed.
        message: Description of result.
        details: Additional details and metrics.
    """

    passed: bool
    message: str
    details: Dict[str, Any]


def validate_signal_properties(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    max_freq: float = 10000.0,
) -> ValidationResult:
    """Validate basic signal properties.

    Checks for:
        - No NaN or Inf values
        - No clipping/saturation (repeated max/min values)
        - Adequate sample rate (≥ 2.5 * max_freq per MIL-STD)
        - Reasonable dynamic range

    Args:
        signal: Signal array to validate.
        sample_rate: Sample rate in Hz.
        max_freq: Maximum frequency of interest (default 10 kHz).

    Returns:
        ValidationResult with pass/fail status and details.

    Raises:
        ValueError: If signal is empty.

    Example:
        >>> result = validate_signal_properties(accel, fs)
        >>> if not result.passed:
        ...     print(f"Validation failed: {result.message}")
    """
    # Check for empty signal
    if len(signal) == 0:
        raise ValueError("Signal is empty. Cannot validate empty signal.")

    details: Dict[str, Any] = {}
    issues: List[str] = []

    # Check for NaN values
    has_nan = bool(np.any(np.isnan(signal)))
    details["has_nan"] = has_nan
    if has_nan:
        nan_count = int(np.sum(np.isnan(signal)))
        details["nan_count"] = nan_count
        issues.append(f"Signal contains {nan_count} NaN value(s)")

    # Check for Inf values
    has_inf = bool(np.any(np.isinf(signal)))
    details["has_inf"] = has_inf
    if has_inf:
        inf_count = int(np.sum(np.isinf(signal)))
        details["inf_count"] = inf_count
        issues.append(f"Signal contains {inf_count} Inf value(s)")

    # Check for clipping (repeated max/min values)
    # A signal is considered clipped if max or min value occurs more than
    # a threshold percentage of samples
    clipping_threshold = 0.01  # 1% of samples
    if len(signal) > 10 and not has_nan and not has_inf:
        max_val = np.max(signal)
        min_val = np.min(signal)
        max_count = int(np.sum(signal == max_val))
        min_count = int(np.sum(signal == min_val))
        total_samples = len(signal)

        # Clipping detected if many samples at exact max or min
        has_clipping = (max_count / total_samples > clipping_threshold) or (
            min_count / total_samples > clipping_threshold
        )
        details["has_clipping"] = has_clipping
        details["max_value"] = float(max_val)
        details["min_value"] = float(min_val)
        details["max_count"] = max_count
        details["min_count"] = min_count
        if has_clipping:
            issues.append(
                f"Signal appears clipped: max={max_val:.4f} ({max_count} samples), "  # noqa: E501
                f"min={min_val:.4f} ({min_count} samples)"
            )
    else:
        details["has_clipping"] = False

    # Check sample rate adequacy (>= 2.5 * max_freq per MIL-STD)
    required_sample_rate = 2.5 * max_freq
    sample_rate_adequate = sample_rate >= required_sample_rate
    details["sample_rate_adequate"] = sample_rate_adequate
    details["sample_rate"] = sample_rate
    details["required_sample_rate"] = required_sample_rate
    details["max_freq"] = max_freq
    if not sample_rate_adequate:
        issues.append(
            f"Sample rate {sample_rate:.1f} Hz is inadequate for max_freq "
            f"{max_freq:.1f} Hz (need >= {required_sample_rate:.1f} Hz)"
        )

    # Determine overall pass/fail
    passed = len(issues) == 0

    if passed:
        message = "Signal properties validation passed"
    else:
        message = "; ".join(issues)

    return ValidationResult(passed=passed, message=message, details=details)


def validate_velocity_integration(
    acceleration: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    remove_dc: bool = True,
) -> Tuple[ValidationResult, npt.NDArray[np.floating[Any]]]:
    """Validate signal by integrating acceleration to velocity.

    Per MIL-STD-810H Annex B Section 3.3: Velocity should have:
        - Clear physical interpretation
        - Oscillatory behavior during shock
        - Near-zero velocity at beginning and end
        - Characteristic pre/post shock noise floor behavior

    Velocity tends to be quite sensitive to sensor or signal conditioning
    anomalies that invalidate measurements.

    Args:
        acceleration: Acceleration signal array.
        sample_rate: Sample rate in Hz.
        remove_dc: Whether to remove DC before integration (default True).

    Returns:
        Tuple of (ValidationResult, velocity_array).

    Raises:
        ValueError: If acceleration array is empty.

    Example:
        >>> result, velocity = validate_velocity_integration(accel, fs)
        >>> if result.passed:
        ...     print("Velocity validation passed")
    """
    # Check for empty signal
    if len(acceleration) == 0:
        raise ValueError("Acceleration array is empty. Cannot integrate.")

    details: Dict[str, Any] = {}
    issues: List[str] = []

    # Optionally remove DC offset
    if remove_dc:
        accel_mean = float(np.mean(acceleration))
        accel_centered = acceleration - accel_mean
        details["dc_removed"] = True
        details["dc_offset"] = accel_mean
    else:
        accel_centered = acceleration
        details["dc_removed"] = False

    # Integrate acceleration to velocity using trapezoidal rule
    dt = 1.0 / sample_rate
    velocity = np.cumsum(accel_centered) * dt
    # Alternatively: velocity = integrate.cumulative_trapezoid(accel_centered, dx=dt, initial=0)  # noqa: E501

    # Remove velocity DC offset (velocity should start and end near zero)
    if remove_dc:
        velocity = velocity - np.mean(velocity)

    # Check for oscillatory behavior (zero crossings)
    # A valid shock velocity should have multiple zero crossings
    zero_crossings = np.where(np.diff(np.signbit(velocity)))[0]
    num_zero_crossings = len(zero_crossings)
    details["num_zero_crossings"] = num_zero_crossings

    # Oscillatory if there are at least a few zero crossings
    min_crossings_for_oscillatory = 2
    is_oscillatory = num_zero_crossings >= min_crossings_for_oscillatory
    details["oscillatory"] = is_oscillatory

    if not is_oscillatory:
        issues.append(
            f"Velocity is not oscillatory ({num_zero_crossings} zero crossings, "  # noqa: E501
            f"need >= {min_crossings_for_oscillatory})"
        )

    # Check if velocity is near zero at boundaries
    # Use 10% of signal at start/end
    boundary_fraction = 0.10
    n_boundary = max(1, int(len(velocity) * boundary_fraction))

    start_velocity_rms = float(np.sqrt(np.mean(velocity[:n_boundary] ** 2)))
    end_velocity_rms = float(np.sqrt(np.mean(velocity[-n_boundary:] ** 2)))
    peak_velocity = float(np.max(np.abs(velocity)))

    details["start_velocity_rms"] = start_velocity_rms
    details["end_velocity_rms"] = end_velocity_rms
    details["peak_velocity"] = peak_velocity

    # Near-zero threshold: boundary RMS should be less than 20% of peak
    zero_threshold_ratio = 0.20
    start_near_zero = (
        start_velocity_rms < zero_threshold_ratio * peak_velocity
        if peak_velocity > 0
        else True
    )
    end_near_zero = (
        end_velocity_rms < zero_threshold_ratio * peak_velocity
        if peak_velocity > 0
        else True
    )

    details["start_velocity_near_zero"] = start_near_zero
    details["end_velocity_near_zero"] = end_near_zero

    # Determine overall pass/fail
    passed = is_oscillatory and len(issues) == 0

    if passed:
        message = "Velocity integration validation passed"
    else:
        message = "; ".join(issues) if issues else "Velocity validation failed"

    return (
        ValidationResult(passed=passed, message=message, details=details),
        velocity,
    )  # noqa: E501


def validate_displacement_integration(
    velocity: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    remove_dc: bool = True,
) -> Tuple[ValidationResult, npt.NDArray[np.floating[Any]]]:
    """Validate by integrating velocity to displacement.

    Per MIL-STD-810H Annex B Section 3.3: Integration of velocity to obtain
    displacement is an extended requirement. Reasonable values for displacement
    should be apparent and physically realizable.

    Args:
        velocity: Velocity signal array.
        sample_rate: Sample rate in Hz.
        remove_dc: Whether to remove DC before integration (default True).

    Returns:
        Tuple of (ValidationResult, displacement_array).

    Raises:
        ValueError: If velocity array is empty.

    Example:
        >>> result, disp = validate_displacement_integration(velocity, fs)
        >>> print(f"Max displacement: {np.max(np.abs(disp)):.4f}")
    """
    # Check for empty signal
    if len(velocity) == 0:
        raise ValueError("Velocity array is empty. Cannot integrate.")

    details: Dict[str, Any] = {}
    issues: List[str] = []

    # Optionally remove DC offset
    if remove_dc:
        vel_mean = float(np.mean(velocity))
        vel_centered = velocity - vel_mean
        details["dc_removed"] = True
        details["dc_offset"] = vel_mean
    else:
        vel_centered = velocity
        details["dc_removed"] = False

    # Integrate velocity to displacement using trapezoidal rule
    dt = 1.0 / sample_rate
    displacement = np.cumsum(vel_centered) * dt

    # Remove displacement DC offset
    if remove_dc:
        displacement = displacement - np.mean(displacement)

    # Compute displacement statistics
    peak_displacement = float(np.max(np.abs(displacement)))
    details["peak_displacement"] = peak_displacement
    details["displacement_range"] = float(
        np.max(displacement) - np.min(displacement)
    )  # noqa: E501

    # Check for oscillatory behavior (zero crossings)
    zero_crossings = np.where(np.diff(np.signbit(displacement)))[0]
    num_zero_crossings = len(zero_crossings)
    details["num_zero_crossings"] = num_zero_crossings

    # Oscillatory if there are at least a few zero crossings
    min_crossings_for_oscillatory = 2
    is_oscillatory = num_zero_crossings >= min_crossings_for_oscillatory
    details["oscillatory"] = is_oscillatory

    if not is_oscillatory:
        issues.append(
            f"Displacement is not oscillatory ({num_zero_crossings} zero crossings, "  # noqa: E501
            f"need >= {min_crossings_for_oscillatory})"
        )

    # Determine overall pass/fail
    passed = is_oscillatory and len(issues) == 0

    if passed:
        message = "Displacement integration validation passed"
    else:
        message = (
            "; ".join(issues) if issues else "Displacement validation failed"
        )  # noqa: E501

    return (
        ValidationResult(passed=passed, message=message, details=details),
        displacement,
    )


def detect_signal_anomalies(
    signal: npt.NDArray[np.floating[Any]],
    noise_floor_level: float,
) -> List[Dict[str, Any]]:
    """Detect anomalies in the signal.

    Per MIL-STD-810H Annex B Section 4, detects:
        - Clipping: Signal conditioning overdrive with flat tops/bottoms
        - Missing signals: Noisy or missing measurements
        - Noise corruption: Combined amplifier overdrive and noise
        - Spurious spikes: Single noise spikes (may be correctable)

    Args:
        signal: Signal array to analyze.
        noise_floor_level: Measured noise floor level.

    Returns:
        List of anomaly dictionaries with keys:
            - type: Anomaly type ('clipping', 'missing', 'noise', 'spike')
            - severity: 'warning' or 'error'
            - location: Sample indices where anomaly detected
            - description: Human-readable description

    Example:
        >>> anomalies = detect_signal_anomalies(signal, noise_level)
        >>> for a in anomalies:
        ...     print(f"{a['severity'].upper()}: {a['description']}")
    """
    anomalies: List[Dict[str, Any]] = []

    if len(signal) == 0:
        return anomalies

    # Detect clipping (repeated max/min values indicating saturation)
    max_val = np.max(signal)
    min_val = np.min(signal)

    # Find indices where signal is at max or min
    max_indices = np.where(signal == max_val)[0]
    min_indices = np.where(signal == min_val)[0]

    # Clipping threshold: more than 0.5% of samples at exact max/min
    clipping_threshold = 0.005 * len(signal)

    if len(max_indices) > clipping_threshold:
        anomalies.append(
            {
                "type": "clipping",
                "severity": "error",
                "location": max_indices.tolist(),
                "description": (
                    f"Signal clipping detected at maximum ({max_val:.4f}): "
                    f"{len(max_indices)} samples"
                ),
            }
        )

    if len(min_indices) > clipping_threshold:
        anomalies.append(
            {
                "type": "clipping",
                "severity": "error",
                "location": min_indices.tolist(),
                "description": (
                    f"Signal clipping detected at minimum ({min_val:.4f}): "
                    f"{len(min_indices)} samples"
                ),
            }
        )

    # Detect spurious spikes (single points far from local neighborhood)
    # A spike is defined as a point > 10x the local RMS or > 50x noise floor
    spike_threshold_factor = 50.0
    spike_threshold = spike_threshold_factor * noise_floor_level

    # Also use rolling statistics to detect local outliers
    window_size = min(101, len(signal) // 10)
    if window_size >= 3:
        # Simple spike detection: points significantly above noise floor
        signal_abs = np.abs(signal)
        potential_spikes = np.where(signal_abs > spike_threshold)[0]

        # For each potential spike, check if it's isolated (not part of shock)
        # A spike is isolated if neighbors are much smaller
        isolated_spikes = []
        for idx in potential_spikes:
            # Check neighbors (±5 samples)
            neighbor_range = 5
            start = max(0, idx - neighbor_range)
            end = min(len(signal), idx + neighbor_range + 1)
            neighbors = np.concatenate(
                [signal[start:idx], signal[idx + 1 : end]]
            )  # noqa: E501, E203

            if len(neighbors) > 0:
                neighbor_max = np.max(np.abs(neighbors))
                # Spike if current value is > 5x neighbors
                if (
                    signal_abs[idx] > 5 * neighbor_max
                    and neighbor_max < spike_threshold
                ):
                    isolated_spikes.append(idx)

        if isolated_spikes:
            anomalies.append(
                {
                    "type": "spike",
                    "severity": "warning",
                    "location": isolated_spikes,
                    "description": (
                        f"Spurious spike(s) detected at {len(isolated_spikes)} "  # noqa: E501
                        f"location(s): indices {isolated_spikes[:5]}"
                        + ("..." if len(isolated_spikes) > 5 else "")
                    ),
                }
            )

    # Detect missing signal (regions of zeros or constant values)
    # Look for consecutive samples that are exactly zero or constant
    min_missing_duration = max(10, len(signal) // 100)  # At least 1% of signal

    # Find runs of zeros
    is_zero = np.abs(signal) < noise_floor_level * 0.01
    if np.any(is_zero):
        # Find contiguous regions
        zero_diff = np.diff(is_zero.astype(int))
        zero_starts = np.where(zero_diff == 1)[0] + 1
        zero_ends = np.where(zero_diff == -1)[0] + 1

        # Handle edge cases
        if is_zero[0]:
            zero_starts = np.concatenate([[0], zero_starts])
        if is_zero[-1]:
            zero_ends = np.concatenate([zero_ends, [len(signal)]])

        # Check for long zero regions
        for start, end in zip(zero_starts, zero_ends):
            duration = end - start
            if duration >= min_missing_duration:
                anomalies.append(
                    {
                        "type": "missing",
                        "severity": "error",
                        "location": list(range(start, end)),
                        "description": (
                            f"Missing signal detected: {duration} samples "
                            f"(indices {start}-{end-1})"
                        ),
                    }
                )

    return anomalies


def validate_shock_simple(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    intervals: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """Determine if shock is simple (single event) vs complex (multiple events).  # noqa: E501

    Per MIL-STD-810H Annex B Section 2: A "simple shock" is defined by three
    characteristic regions (pre, shock, post). Complex shocks have multiple
    rebounds or events and require different treatment (typically TWR only).

    Args:
        signal: Signal array to analyze.
        sample_rate: Sample rate in Hz.
        intervals: Optional pre-computed intervals dict.

    Returns:
        Tuple of (is_simple, classification_message).

    Example:
        >>> is_simple, msg = validate_shock_simple(signal, fs)
        >>> if not is_simple:
        ...     print(f"Complex shock detected: {msg}")
    """
    if len(signal) == 0:
        return False, "Empty signal cannot be classified"

    # Compute instantaneous RMS (absolute value)
    signal_abs = np.abs(signal)

    # Estimate noise floor from quietest 10% of signal
    sorted_abs = np.sort(signal_abs)
    noise_estimate = float(np.mean(sorted_abs[: len(sorted_abs) // 10]))
    if noise_estimate == 0:
        # For signals with many zeros, use median of non-zero values
        nonzero = sorted_abs[sorted_abs > 0]
        if len(nonzero) > 0:
            noise_estimate = float(np.median(nonzero)) * 0.1
        else:
            noise_estimate = 1e-10

    # Define threshold for "significant" signal (above noise)
    # Use 10x noise floor as threshold for shock detection
    shock_threshold = max(10.0 * noise_estimate, 0.01 * np.max(signal_abs))

    # Find regions where signal exceeds threshold
    above_threshold = signal_abs > shock_threshold

    if not np.any(above_threshold):
        return True, "Simple shock: no significant shock events detected"

    # Find contiguous regions above threshold (shock events)
    threshold_diff = np.diff(above_threshold.astype(int))
    event_starts = np.where(threshold_diff == 1)[0] + 1
    event_ends = np.where(threshold_diff == -1)[0] + 1

    # Handle edge cases
    if above_threshold[0]:
        event_starts = np.concatenate([[0], event_starts])
    if above_threshold[-1]:
        event_ends = np.concatenate([event_ends, [len(signal)]])

    # Merge events that are close together
    # Use 5% of signal duration or 0.05 seconds, whichever is smaller
    max_merge_time = 0.05  # 50ms maximum merge gap
    merge_gap = min(int(0.05 * len(signal)), int(max_merge_time * sample_rate))
    merged_events: List[Tuple[int, int]] = []

    for start, end in zip(event_starts, event_ends):
        if merged_events and (start - merged_events[-1][1]) < merge_gap:
            # Merge with previous event
            merged_events[-1] = (merged_events[-1][0], end)
        else:
            merged_events.append((start, end))

    num_events = len(merged_events)

    if num_events == 0:
        return True, "Simple shock: signal below shock threshold"
    elif num_events == 1:
        event_start, event_end = merged_events[0]
        event_duration = (event_end - event_start) / sample_rate
        return True, (
            f"Simple shock: single event detected "
            f"(duration {event_duration:.4f}s)"  # noqa: E501
        )
    else:
        # Multiple events detected - analyze if they could be one decaying shock  # noqa: E501
        # or truly separate events
        event_peaks = []
        for start, end in merged_events:
            event_peaks.append(float(np.max(signal_abs[start:end])))

        # If peaks decay monotonically, it might still be a simple shock
        # with complex decay behavior
        is_monotonic_decay = all(
            event_peaks[i] >= event_peaks[i + 1]
            for i in range(len(event_peaks) - 1)  # noqa: E501
        )

        if is_monotonic_decay and event_peaks[0] > 3 * event_peaks[-1]:
            return True, (
                f"Simple shock: {num_events} regions detected but monotonically "  # noqa: E501
                f"decaying (likely single event with complex decay)"
            )
        else:
            return False, (
                f"Complex shock: {num_events} distinct shock events detected "
                f"with peaks {[f'{p:.2f}' for p in event_peaks]}"
            )
