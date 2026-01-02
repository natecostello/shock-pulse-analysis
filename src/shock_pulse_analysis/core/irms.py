"""
Instantaneous RMS calculation for shock pulse analysis.

This module provides functions to compute the instantaneous RMS of a
shock pulse time series.
"""

import numpy as np
from scipy.signal import detrend

from shock_pulse_analysis.core.validators import validate_signal_time


def compute_irms(signal: np.ndarray, time: np.ndarray) -> np.ndarray:
    """
    Compute instantaneous RMS (point-by-point absolute value after DC removal).

    The instantaneous RMS is computed as |a(t)| after removing DC offset,
    as described in MIL-STD-810H Method 516.8 Annex B.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.

    Returns
    -------
    np.ndarray
        IRMS values, same length as input signal.

    Raises
    ------
    TypeError
        If signal or time is not a numpy ndarray.
    ValueError
        If signal and time arrays have different lengths or are empty.

    Notes
    -----
    Per MIL-STD-810H:
    - "The instantaneous rms level is defined as: irms_a(t) = sqrt(a(t)²)
      for 0 ≤ t ≤ T" (§3.2, Annex B)
    - "It is assumed that any DC offset in a digitized measurement signal
      a(t) has been removed prior to computing irms_a." (§3.2)
    - "Observe that irms_a is computed point by point." (§3.2)
    - "It is not recommended that the instantaneous rms values be smoothed
      through short-time-averaging." (§3.2)
    """
    validate_signal_time(signal, time)

    # Remove DC offset
    signal_detrended = detrend(signal, type="constant")

    # Compute point-by-point IRMS: sqrt(a(t)²) = |a(t)|
    irms = np.abs(signal_detrended)

    return irms
