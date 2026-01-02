"""
Crest factor calculation for shock pulse analysis.

This module provides functions to compute the crest factor of a shock pulse,
which is used to determine the energy concentration interval T_E.
"""

import numpy as np


def compute_crest_factor(
    signal: np.ndarray,
    time: np.ndarray,
    t_e: tuple[float, float],
) -> float:
    """
    Compute maximum crest factor over T_e interval.

    The crest factor CF = A_pk / RMS is computed in small intervals over
    the shock duration T_e, and the maximum value is returned.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.
    t_e : tuple[float, float]
        Shock duration interval (start_time, end_time) in seconds.

    Returns
    -------
    float
        Maximum crest factor CF = A_pk / RMS.

    Raises
    ------
    ValueError
        If signal and time arrays have different lengths or are empty.
        If t_e interval is invalid.

    Notes
    -----
    Per MIL-STD-810H:
    - "The crest factor CF = A_pk / RMS, associated with the single shock..."
      (§1.3.2)
    - "The crest factor is computed in small intervals over the duration T_e
      (e.g., T_e/10), and the maximum crest factor computed on the individual
      intervals is defined as CF." (§1.3.2)
    - "In the event T_E is not provided, the test operator should assume
      the CF to be 3." (default fallback)
    - Example from standard: CF ≈ 5 for the example shock.
    """
    raise NotImplementedError("compute_crest_factor not yet implemented")
