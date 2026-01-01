"""
Plotting utility module.

This module provides visualization functions for shock pulse analysis,
including signal plots, instantaneous RMS displays, and interval markers.

Per MIL-STD-810H: Visual inspection of instantaneous RMS (in dB) and
time interval boundaries is essential for validation.

Functions:
    plot_signal_overview: Plot signal with basic annotations.
    plot_instantaneous_rms: Plot IRMS in linear and dB scales.
    plot_all_intervals: Plot signal with T_pre, T_e, T_E, T_post marked.
    plot_validation_results: Plot velocity/displacement validation.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt


def plot_signal_overview(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    title: str = "Shock Signal Overview",
    time: Optional[npt.NDArray[np.floating[Any]]] = None,
    figsize: Tuple[float, float] = (12, 4),
    output_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Plot signal overview with basic annotations.

    Creates a simple time-series plot of the signal with proper axis labels.

    Args:
        signal: Signal array to plot.
        sample_rate: Sample rate in Hz.
        title: Plot title.
        time: Optional time array. Computed from sample_rate if None.
        figsize: Figure size in inches (width, height).
        output_path: Optional path to save figure.

    Returns:
        Matplotlib figure object.

    Example:
        >>> fig = plot_signal_overview(accel, fs, title="Drop Shock")
        >>> fig.savefig("shock_plot.png")
    """
    # TODO: Implement signal overview plot
    raise NotImplementedError("Signal overview plotting not yet implemented")


def plot_instantaneous_rms(
    signal: npt.NDArray[np.floating[Any]],
    irms: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    show_db: bool = True,
    threshold_db: Optional[float] = -20.0,
    figsize: Tuple[float, float] = (12, 8),
    output_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Plot instantaneous RMS in linear and optionally dB scales.

    Per MIL-STD-810H Annex B Figure 516.8B-3: Plots should include both
    signal and instantaneous RMS, with dB scale showing threshold levels.

    Args:
        signal: Original signal array.
        irms: Instantaneous RMS array.
        sample_rate: Sample rate in Hz.
        show_db: Whether to include dB plot (default True).
        threshold_db: Optional threshold line in dB plot (default -20 dB).
        figsize: Figure size in inches.
        output_path: Optional path to save figure.

    Returns:
        Matplotlib figure object.

    Example:
        >>> irms = compute_instantaneous_rms(accel)
        >>> fig = plot_instantaneous_rms(accel, irms, fs)
    """
    # TODO: Implement IRMS plotting
    raise NotImplementedError("IRMS plotting not yet implemented")


def plot_all_intervals(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    intervals: Dict[str, Any],
    figsize: Tuple[float, float] = (14, 6),
    output_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Plot signal with all time intervals marked.

    Creates a comprehensive plot showing:
        - Original signal
        - T_pre region (shaded)
        - T_e boundaries (vertical lines)
        - T_E region (highlighted)
        - T_post region (shaded)
        - Peak amplitude marker
        - Energy threshold line

    Args:
        signal: Signal array to plot.
        sample_rate: Sample rate in Hz.
        intervals: Dict or ShockIntervals with interval information:
            - t_pre, t_e, t_E, t_post (durations)
            - t_pre_idx, t_e_idx, t_E_start_idx, t_E_end_idx (indices)
            - peak_amplitude, crest_factor (for threshold)
        figsize: Figure size in inches.
        output_path: Optional path to save figure.

    Returns:
        Matplotlib figure object.

    Example:
        >>> intervals = compute_all_intervals(signal, fs)
        >>> fig = plot_all_intervals(signal, fs, intervals)
    """
    # TODO: Implement interval plotting
    raise NotImplementedError("Interval plotting not yet implemented")


def plot_validation_results(
    acceleration: npt.NDArray[np.floating[Any]],
    velocity: npt.NDArray[np.floating[Any]],
    displacement: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    figsize: Tuple[float, float] = (12, 10),
    output_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Plot acceleration, velocity, and displacement for validation.

    Per MIL-STD-810H Annex B Section 3.3: Velocity and displacement validation
    plots help identify measurement anomalies and ensure physical realizability.

    Creates a 3-panel plot showing:
        - Acceleration (original signal)
        - Velocity (integrated acceleration)
        - Displacement (integrated velocity)

    Args:
        acceleration: Acceleration signal array.
        velocity: Velocity signal array (integrated from acceleration).
        displacement: Displacement signal array (integrated from velocity).
        sample_rate: Sample rate in Hz.
        figsize: Figure size in inches.
        output_path: Optional path to save figure.

    Returns:
        Matplotlib figure object.

    Example:
        >>> vel_result, velocity = validate_velocity_integration(accel, fs)
        >>> disp_result, displacement = validate_displacement_integration(velocity, fs)
        >>> fig = plot_validation_results(accel, velocity, displacement, fs)
    """
    # TODO: Implement validation plotting
    raise NotImplementedError("Validation plotting not yet implemented")
