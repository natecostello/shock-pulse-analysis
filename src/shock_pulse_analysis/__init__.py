"""
shock_pulse_analysis - A Python package for shock pulse time domain analysis.

This package provides tools for identifying time domain features of shock pulses
as described in MIL-STD-810H Change 1, Method 516.8 Annex A and B.

Features:
    - Measurement system noise floor detection
    - T_pre: Time interval preceding the shock pulse
    - T_e: Shock duration
    - T_E: Interval with highest concentration of energy
    - T_post: Time from shock termination until signal approaches noise floor

Example:
    >>> from shock_pulse_analysis import analyze_shock
    >>> results = analyze_shock(signal, time)
    >>> print(results['t_e'])  # Shock duration interval
"""

__version__ = "0.0.0"
__author__ = "Author"
__email__ = "author@example.com"

from shock_pulse_analysis.core.noise_floor import detect_noise_floor
from shock_pulse_analysis.core.irms import compute_irms
from shock_pulse_analysis.core.crest_factor import compute_crest_factor
from shock_pulse_analysis.core.intervals import (
    find_t_pre,
    find_t_e,
    find_t_E,
    find_t_post,
    analyze_shock,
)
from shock_pulse_analysis.utils.plotting import plot_shock_analysis

__all__ = [
    "__version__",
    "detect_noise_floor",
    "compute_irms",
    "compute_crest_factor",
    "find_t_pre",
    "find_t_e",
    "find_t_E",
    "find_t_post",
    "analyze_shock",
    "plot_shock_analysis",
]
