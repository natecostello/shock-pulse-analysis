"""
Utility modules for shock pulse analysis.

This package contains utility functions for:
    - signal_processing: Signal processing utilities (filtering, integration)
    - data_io: Data import/export in various formats
    - plotting: Visualization utilities
"""

from shock_pulse_analysis.utils.data_io import (
    export_results_csv,
    export_results_json,
    load_ascii,
    load_csv,
    load_mat,
    save_processed_signal,
)
from shock_pulse_analysis.utils.plotting import (
    plot_all_intervals,
    plot_analysis_summary,
    plot_instantaneous_rms,
    plot_signal_overview,
    plot_validation_results,
)
from shock_pulse_analysis.utils.signal_processing import (
    apply_bandpass_filter,
    apply_highpass_filter,
    compute_fft,
    compute_moving_average,
    find_zero_crossings,
    integrate_signal,
    remove_dc_offset,
    resample_signal,
)

__all__ = [
    # signal_processing
    "remove_dc_offset",
    "integrate_signal",
    "apply_bandpass_filter",
    "apply_highpass_filter",
    "resample_signal",
    "compute_fft",
    "find_zero_crossings",
    "compute_moving_average",
    # data_io
    "load_csv",
    "load_ascii",
    "load_mat",
    "export_results_json",
    "export_results_csv",
    "save_processed_signal",
    # plotting
    "plot_signal_overview",
    "plot_instantaneous_rms",
    "plot_all_intervals",
    "plot_validation_results",
    "plot_analysis_summary",
]
