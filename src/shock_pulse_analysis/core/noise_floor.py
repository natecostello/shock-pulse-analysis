"""
Noise floor detection for shock pulse analysis.

This module provides functions to detect the measurement system noise floor
from shock pulse time series data.
"""

import numpy as np
from scipy import signal as scipy_signal

from shock_pulse_analysis.core.validators import validate_signal_time


def detect_noise_floor(signal: np.ndarray, time: np.ndarray) -> float:
    """
    Detect the measurement system noise floor RMS from pre-shock region.

    The noise floor is identified as the RMS amplitude of the stationary
    pre-shock region of the signal, as described in MIL-STD-810H Method 516.8.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.

    Returns
    -------
    float
        RMS amplitude of the noise floor (in measurement units).

    Raises
    ------
    TypeError
        If signal or time is not a numpy ndarray.
    ValueError
        If signal and time arrays have different lengths or are empty.

    Notes
    -----
    Per MIL-STD-810H:
    - "An initial low amplitude stationary random measurement termed the
      measurement system noise floor." (§1.2)
    - The noise floor should be stationary and Gaussian; periodic components
      indicate signal conditioning issues.
    - SNR should be ≥60 dB for valid measurements.

    The algorithm identifies the pre-shock region by finding where the signal
    first exceeds a threshold based on the median absolute deviation (MAD),
    which is robust to outliers from the shock pulse.
    """
    validate_signal_time(signal, time)

    # Remove DC offset
    signal_detrended = scipy_signal.detrend(signal, type="constant")

    n = len(signal)

    # Window size: small enough to fit in pre-shock region
    # Use ~100 samples or 0.5% of signal, whichever is larger (but cap at 500)
    window_size = min(500, max(100, n // 200))

    if n <= window_size:
        # Signal too short for windowing - use entire signal
        noise_rms = float(np.sqrt(np.mean(signal_detrended**2)))
        return noise_rms

    # Compute RMS in sliding windows from the START of the signal
    # Pre-shock region is at the beginning per MIL-STD-810H
    step = max(1, window_size // 2)  # 50% overlap
    window_rms_values = []
    window_starts = []

    for start in range(0, n - window_size + 1, step):
        end = start + window_size
        window_rms = np.sqrt(np.mean(signal_detrended[start:end] ** 2))
        window_rms_values.append(window_rms)
        window_starts.append(start)

    window_rms_values = np.array(window_rms_values)
    window_starts = np.array(window_starts)

    # Find the minimum RMS value - this represents the noise floor
    min_rms = np.min(window_rms_values)

    # The noise floor is characterized by windows with RMS close to minimum
    # Use windows within 2x of minimum (noise should be stationary)
    noise_threshold = min_rms * 2.0
    noise_windows = window_rms_values <= noise_threshold

    # Additionally, prioritize early windows (pre-shock region is at start)
    # Use the first consecutive run of low-RMS windows
    if np.any(noise_windows):
        # Find first stretch of noise-like windows at the beginning
        first_noise_idx = np.argmax(noise_windows)  # First True

        # Check if noise region starts near the beginning
        if first_noise_idx <= 5:  # Within first few windows
            # Find where the noise region ends (RMS jumps up)
            end_idx = first_noise_idx
            for i in range(first_noise_idx, len(noise_windows)):
                if noise_windows[i]:
                    end_idx = i
                else:
                    # Allow small gaps (1-2 windows)
                    if i + 2 < len(noise_windows) and np.any(noise_windows[i : i + 3]):
                        continue
                    break

            # Use windows from start to end of pre-shock region
            pre_shock_windows = window_rms_values[: end_idx + 1]
            noise_rms = float(np.median(pre_shock_windows))
        else:
            # Noise region not at start - use minimum windows
            noise_rms = float(np.median(window_rms_values[noise_windows]))
    else:
        # Fallback to minimum
        noise_rms = float(min_rms)

    return noise_rms
