"""Core modules for shock pulse analysis."""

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

__all__ = [
    "detect_noise_floor",
    "compute_irms",
    "compute_crest_factor",
    "find_t_pre",
    "find_t_e",
    "find_t_E",
    "find_t_post",
    "analyze_shock",
]
