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
    >>> from shock_pulse_analysis import ShockPulseAnalyzer
    >>> analyzer = ShockPulseAnalyzer()
    >>> results = analyzer.analyze_shock(signal, sample_rate=102400)
"""

__version__ = "0.0.0"
__author__ = "Author"
__email__ = "author@example.com"

from shock_pulse_analysis.main import ShockPulseAnalyzer

__all__ = [
    "__version__",
    "ShockPulseAnalyzer",
]
