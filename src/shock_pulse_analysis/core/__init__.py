"""
Core analysis modules for shock pulse analysis.

This package contains the core analysis functionality:
    - noise_floor: Noise floor detection and characterization
    - time_intervals: T_pre, T_e, T_E, T_post identification
    - instantaneous_rms: Instantaneous RMS computation
    - crest_factor: Crest factor computation
    - validators: Signal validation functions
"""

from shock_pulse_analysis.core.crest_factor import (
    compute_crest_factor,
    compute_energy_threshold,
    compute_maximum_crest_factor,
)
from shock_pulse_analysis.core.instantaneous_rms import (
    compute_instantaneous_rms,
    compute_irms_db,
    find_peak_irms,
    identify_shock_region_from_irms,
)
from shock_pulse_analysis.core.noise_floor import (
    compute_snr,
    detect_noise_floor,
    validate_noise_floor,
)
from shock_pulse_analysis.core.time_intervals import (
    compute_all_intervals,
    identify_t_e,
    identify_t_E,
    identify_t_post,
    identify_t_pre,
)
from shock_pulse_analysis.core.validators import (
    detect_signal_anomalies,
    validate_displacement_integration,
    validate_shock_simple,
    validate_signal_properties,
    validate_velocity_integration,
)

__all__ = [
    # noise_floor
    "detect_noise_floor",
    "compute_snr",
    "validate_noise_floor",
    # instantaneous_rms
    "compute_instantaneous_rms",
    "find_peak_irms",
    "compute_irms_db",
    "identify_shock_region_from_irms",
    # crest_factor
    "compute_crest_factor",
    "compute_maximum_crest_factor",
    "compute_energy_threshold",
    # time_intervals
    "identify_t_pre",
    "identify_t_e",
    "identify_t_E",
    "identify_t_post",
    "compute_all_intervals",
    # validators
    "validate_signal_properties",
    "validate_velocity_integration",
    "validate_displacement_integration",
    "detect_signal_anomalies",
    "validate_shock_simple",
]
