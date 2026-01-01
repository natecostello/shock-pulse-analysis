"""
Signal processing utility module.

This module provides signal processing functions commonly needed for shock
pulse analysis, including filtering, integration, and spectral analysis.

Per MIL-STD-810H requirements:
    - DC offset removal is required before computing instantaneous RMS
    - Integration to velocity/displacement is needed for validation
    - Sample rate should be ≥2.5× highest frequency of interest

Functions:
    remove_dc_offset: Remove DC offset from signal.
    integrate_signal: Integrate signal (acceleration → velocity → displacement).
    apply_bandpass_filter: Apply bandpass filter to signal.
    apply_highpass_filter: Apply highpass filter for DC removal.
    resample_signal: Resample signal to different rate.
    compute_fft: Compute FFT and frequency content.
"""

from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt


def remove_dc_offset(
    signal: npt.NDArray[np.floating[Any]],
    method: str = "mean",
) -> npt.NDArray[np.floating[Any]]:
    """Remove DC offset from signal.

    Per MIL-STD-810H: DC offset must be removed before computing instantaneous
    RMS for accurate shock characterization.

    Args:
        signal: Input signal array.
        method: Removal method - 'mean' (subtract mean), 'median' (subtract
            median), or 'linear' (remove linear trend).

    Returns:
        Signal with DC offset removed.

    Raises:
        ValueError: If signal is empty or method is invalid.

    Example:
        >>> signal_no_dc = remove_dc_offset(acceleration, method='mean')
    """
    if len(signal) == 0:
        raise ValueError("Signal is empty. Cannot remove DC offset.")

    valid_methods = ["mean", "median", "linear"]
    if method not in valid_methods:
        raise ValueError(
            f"Invalid method '{method}'. Must be one of {valid_methods}."
        )

    if method == "mean":
        return signal - np.mean(signal)
    elif method == "median":
        return signal - np.median(signal)
    else:  # linear
        # Remove linear trend using least squares fit
        n = len(signal)
        x = np.arange(n)
        # Compute linear fit coefficients
        x_mean = np.mean(x)
        signal_mean = np.mean(signal)
        slope = np.sum((x - x_mean) * (signal - signal_mean)) / np.sum(
            (x - x_mean) ** 2
        )
        intercept = signal_mean - slope * x_mean
        trend = slope * x + intercept
        return signal - trend


def integrate_signal(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    method: str = "cumtrapz",
    remove_dc: bool = True,
) -> npt.NDArray[np.floating[Any]]:
    """Integrate signal using numerical integration.

    Commonly used to convert:
        - Acceleration → Velocity
        - Velocity → Displacement

    Per MIL-STD-810H: Integration should produce physically realizable results.
    Velocity should be oscillatory during shock with near-zero values at
    boundaries.

    Args:
        signal: Input signal array.
        sample_rate: Sample rate in Hz.
        method: Integration method - 'cumtrapz' (trapezoidal) or 'cumsum'.
        remove_dc: Whether to remove DC from result (default True).

    Returns:
        Integrated signal array.

    Raises:
        ValueError: If signal is empty or sample_rate is invalid.
        ValueError: If method is not 'cumtrapz' or 'cumsum'.

    Example:
        >>> velocity = integrate_signal(acceleration, fs)
        >>> displacement = integrate_signal(velocity, fs)
    """
    signal = np.asarray(signal, dtype=np.float64)

    if signal.size == 0:
        raise ValueError("Signal cannot be empty")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")
    if method not in ("cumtrapz", "cumsum"):
        raise ValueError(f"Method must be 'cumtrapz' or 'cumsum', got '{method}'")

    # Time step for integration
    dt = 1.0 / sample_rate

    # Perform numerical integration
    if method == "cumtrapz":
        # Trapezoidal rule - more accurate
        # cumtrapz returns n-1 points, prepend zero for same length
        from scipy.integrate import cumulative_trapezoid

        integrated = cumulative_trapezoid(signal, dx=dt, initial=0)
    else:
        # Simple cumulative sum (Euler integration)
        integrated = np.cumsum(signal) * dt

    # Optionally remove DC offset from result
    if remove_dc:
        integrated = integrated - np.mean(integrated)

    return integrated


def apply_bandpass_filter(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    low_freq: float,
    high_freq: float,
    order: int = 4,
) -> npt.NDArray[np.floating[Any]]:
    """Apply bandpass filter to signal.

    Uses a Butterworth filter for flat passband response.

    Args:
        signal: Input signal array.
        sample_rate: Sample rate in Hz.
        low_freq: Low cutoff frequency in Hz.
        high_freq: High cutoff frequency in Hz.
        order: Filter order (default 4).

    Returns:
        Filtered signal array.

    Example:
        >>> filtered = apply_bandpass_filter(signal, fs, 10, 5000)
    """
    # TODO: Implement bandpass filter
    raise NotImplementedError("Bandpass filter not yet implemented")


def apply_highpass_filter(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    cutoff_freq: float,
    order: int = 2,
) -> npt.NDArray[np.floating[Any]]:
    """Apply highpass filter for DC/low-frequency removal.

    Per MIL-STD-810H: Measurement system should have low-frequency response
    appropriate for shock characterization. Highpass filter can remove
    unwanted low-frequency content.

    Args:
        signal: Input signal array.
        sample_rate: Sample rate in Hz.
        cutoff_freq: Cutoff frequency in Hz.
        order: Filter order (default 2).

    Returns:
        Filtered signal array.

    Raises:
        ValueError: If signal is empty or cutoff_freq exceeds Nyquist.

    Example:
        >>> filtered = apply_highpass_filter(signal, fs, 1.0)  # Remove < 1 Hz
    """
    from scipy.signal import butter, sosfilt

    signal = np.asarray(signal, dtype=np.float64)

    if signal.size == 0:
        raise ValueError("Signal cannot be empty")

    nyquist = sample_rate / 2.0
    if cutoff_freq >= nyquist:
        raise ValueError(
            f"Cutoff frequency ({cutoff_freq} Hz) must be less than "
            f"Nyquist frequency ({nyquist} Hz)"
        )
    if cutoff_freq <= 0:
        raise ValueError("Cutoff frequency must be positive")

    # Normalize cutoff frequency
    normalized_cutoff = cutoff_freq / nyquist

    # Design Butterworth highpass filter using second-order sections (SOS)
    # for numerical stability
    sos = butter(order, normalized_cutoff, btype="high", output="sos")

    # Apply filter using sosfilt (forward pass only)
    # For zero-phase, we could use sosfiltfilt, but that adds latency issues
    filtered = sosfilt(sos, signal)

    return filtered


def resample_signal(
    signal: npt.NDArray[np.floating[Any]],
    original_rate: float,
    target_rate: float,
) -> Tuple[npt.NDArray[np.floating[Any]], float]:
    """Resample signal to a different sample rate.

    Per MIL-STD-810H: Sample rate should be ≥2.5× the highest frequency of
    interest. Resampling may be needed to standardize data.

    Args:
        signal: Input signal array.
        original_rate: Original sample rate in Hz.
        target_rate: Target sample rate in Hz.

    Returns:
        Tuple of (resampled_signal, actual_rate).

    Example:
        >>> resampled, new_fs = resample_signal(signal, 50000, 102400)
    """
    # TODO: Implement signal resampling
    raise NotImplementedError("Signal resampling not yet implemented")


def compute_fft(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    window: Optional[str] = "hann",
    nfft: Optional[int] = None,
) -> Tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
    """Compute FFT and return frequency content.

    Useful for spectral analysis and identifying frequency content of shock.

    Args:
        signal: Input signal array.
        sample_rate: Sample rate in Hz.
        window: Window function name or None (default 'hann').
        nfft: FFT length (default: signal length, zero-padded to power of 2).

    Returns:
        Tuple of (frequencies, magnitudes) arrays.

    Example:
        >>> freqs, mags = compute_fft(signal, fs)
        >>> peak_freq = freqs[np.argmax(mags)]
    """
    # TODO: Implement FFT computation
    raise NotImplementedError("FFT computation not yet implemented")


def find_zero_crossings(
    signal: npt.NDArray[np.floating[Any]],
    threshold: float = 0.0,
) -> npt.NDArray[np.intp]:
    """Find indices where signal crosses a threshold.

    Used for identifying oscillation periods and signal boundaries.
    Per MIL-STD-810H: Useful for analyzing oscillatory behavior in velocity
    and displacement signals.

    Args:
        signal: Input signal array.
        threshold: Crossing threshold value (default 0.0).

    Returns:
        Array of indices where crossings occur.

    Raises:
        ValueError: If signal is empty.

    Example:
        >>> crossings = find_zero_crossings(velocity, threshold=0.0)
        >>> num_oscillations = len(crossings) // 2
    """
    signal = np.asarray(signal, dtype=np.float64)

    if signal.size == 0:
        raise ValueError("Signal cannot be empty")

    # Shift signal by threshold to find crossings at zero
    shifted = signal - threshold

    # Find sign changes: where product of consecutive samples is negative
    # or current sample is zero and previous is non-zero
    sign_changes = shifted[:-1] * shifted[1:] < 0

    # Get indices where crossings occur (return index of first point in crossing pair)
    crossing_indices = np.where(sign_changes)[0]

    return crossing_indices


def compute_moving_average(
    signal: npt.NDArray[np.floating[Any]],
    window_size: int,
) -> npt.NDArray[np.floating[Any]]:
    """Compute moving average for signal smoothing.

    Useful for reducing noise while preserving signal shape.

    Args:
        signal: Input signal array.
        window_size: Number of samples in averaging window.

    Returns:
        Smoothed signal array (same length as input, using edge padding).

    Raises:
        ValueError: If signal is empty or window_size is invalid.

    Example:
        >>> smoothed = compute_moving_average(noisy_signal, window_size=10)
    """
    signal = np.asarray(signal, dtype=np.float64)

    if signal.size == 0:
        raise ValueError("Signal cannot be empty")
    if window_size < 1:
        raise ValueError(f"Window size must be >= 1, got {window_size}")

    # Window size of 1 returns the original signal
    if window_size == 1:
        return signal.copy()

    # Use convolution with uniform weights for moving average
    # Pad signal at edges to maintain length
    kernel = np.ones(window_size) / window_size

    # Pad signal with edge values (reflect mode handles edge effects)
    pad_size = window_size // 2
    padded = np.pad(signal, (pad_size, pad_size), mode="edge")

    # Apply convolution (valid mode since we've padded)
    smoothed = np.convolve(padded, kernel, mode="valid")

    # Ensure output matches input length
    if len(smoothed) > len(signal):
        smoothed = smoothed[: len(signal)]
    elif len(smoothed) < len(signal):
        # This shouldn't happen with proper padding, but handle just in case
        smoothed = np.pad(smoothed, (0, len(signal) - len(smoothed)), mode="edge")

    return smoothed
