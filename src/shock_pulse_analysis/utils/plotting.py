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
    plot_analysis_summary: Comprehensive multi-panel plot.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt


def plot_signal_overview(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    title: str = "Shock Signal Overview",
    time: Optional[npt.NDArray[np.floating[Any]]] = None,
    figsize: Tuple[float, float] = (12, 4),
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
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
    if time is None:
        time = np.arange(len(signal)) / sample_rate

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(time * 1000, signal, "b-", linewidth=0.5)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="k", linewidth=0.5)

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_instantaneous_rms(
    signal: npt.NDArray[np.floating[Any]],
    irms: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    show_db: bool = True,
    threshold_db: Optional[float] = -20.0,
    figsize: Tuple[float, float] = (12, 8),
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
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
    time = np.arange(len(signal)) / sample_rate
    time_ms = time * 1000

    n_plots = 3 if show_db else 2
    fig, axes = plt.subplots(n_plots, 1, figsize=figsize, sharex=True)

    # Plot 1: Original signal
    axes[0].plot(time_ms, signal, "b-", linewidth=0.5)
    axes[0].set_ylabel("Signal Amplitude")
    axes[0].set_title("Shock Signal with Instantaneous RMS")
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color="k", linewidth=0.5)

    # Plot 2: IRMS (linear)
    axes[1].plot(time_ms, irms, "r-", linewidth=0.8, label="IRMS")
    axes[1].set_ylabel("IRMS (linear)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    # Plot 3: IRMS (dB) if requested
    if show_db:
        # Avoid log of zero
        irms_safe = np.maximum(irms, np.finfo(float).eps)
        irms_peak = np.max(irms_safe)
        irms_db = 20 * np.log10(irms_safe / irms_peak)

        axes[2].plot(time_ms, irms_db, "g-", linewidth=0.8, label="IRMS (dB)")
        axes[2].set_ylabel("IRMS (dB re peak)")
        axes[2].set_xlabel("Time (ms)")
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim([-60, 5])

        if threshold_db is not None:
            axes[2].axhline(
                y=threshold_db,
                color="r",
                linestyle="--",
                linewidth=1,
                label="Threshold",
            )
        axes[2].legend(loc="upper right")
    else:
        axes[1].set_xlabel("Time (ms)")

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_all_intervals(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    intervals: Dict[str, Any],
    figsize: Tuple[float, float] = (14, 6),
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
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
    n_samples = len(signal)
    time = np.arange(n_samples) / sample_rate
    time_ms = time * 1000

    fig, ax = plt.subplots(figsize=figsize)

    # Plot signal
    ax.plot(time_ms, signal, "b-", linewidth=0.5, label="Signal")

    # Extract interval info with defaults
    t_pre = intervals.get("t_pre", 0)
    t_E = intervals.get("t_E", 0)
    t_post = intervals.get("t_post", 0)

    # Get indices if available, otherwise compute from durations
    t_pre_end_idx = intervals.get("t_pre_end_idx")
    t_e_start_idx = intervals.get("t_e_start_idx")
    t_e_end_idx = intervals.get("t_e_end_idx")
    t_E_start_idx = intervals.get("t_E_start_idx")
    t_E_end_idx = intervals.get("t_E_end_idx")

    # Shade T_pre region (before shock)
    if t_pre_end_idx is not None:
        ax.axvspan(
            0,
            time_ms[min(t_pre_end_idx, n_samples - 1)],
            alpha=0.2,
            color="gray",
            label=f"T_pre = {t_pre*1000:.2f} ms",
        )

    # Mark T_e boundaries
    if t_e_start_idx is not None and t_e_end_idx is not None:
        ax.axvline(
            time_ms[min(t_e_start_idx, n_samples - 1)],
            color="green",
            linestyle="--",
            linewidth=1.5,
            label="T_e start",
        )
        ax.axvline(
            time_ms[min(t_e_end_idx, n_samples - 1)],
            color="green",
            linestyle="-.",
            linewidth=1.5,
            label="T_e end",
        )

    # Highlight T_E region (effective duration)
    if t_E_start_idx is not None and t_E_end_idx is not None:
        ax.axvspan(
            time_ms[min(t_E_start_idx, n_samples - 1)],
            time_ms[min(t_E_end_idx, n_samples - 1)],
            alpha=0.3,
            color="orange",
            label=f"T_E = {t_E*1000:.2f} ms",
        )

    # Shade T_post region
    if t_e_end_idx is not None:
        ax.axvspan(
            time_ms[min(t_e_end_idx, n_samples - 1)],
            time_ms[-1],
            alpha=0.15,
            color="purple",
            label=f"T_post = {t_post*1000:.2f} ms",
        )

    # Mark peak amplitude
    peak_amp = intervals.get("peak_amplitude")
    if peak_amp is not None:
        peak_idx = np.argmax(np.abs(signal))
        ax.plot(
            time_ms[peak_idx],
            signal[peak_idx],
            "ro",
            markersize=8,
            label=f"Peak = {peak_amp:.1f}",
        )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Shock Signal with Time Intervals")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_validation_results(
    acceleration: npt.NDArray[np.floating[Any]],
    velocity: npt.NDArray[np.floating[Any]],
    displacement: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    figsize: Tuple[float, float] = (12, 10),
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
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
    time = np.arange(len(acceleration)) / sample_rate
    time_ms = time * 1000

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    # Plot acceleration
    axes[0].plot(time_ms, acceleration, "b-", linewidth=0.5)
    axes[0].set_ylabel("Acceleration")
    axes[0].set_title("Validation: Acceleration, Velocity, Displacement")
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color="k", linewidth=0.5)

    # Plot velocity
    axes[1].plot(time_ms, velocity, "g-", linewidth=0.5)
    axes[1].set_ylabel("Velocity")
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color="k", linewidth=0.5)

    # Mark velocity endpoints
    axes[1].axhline(y=velocity[0], color="r", linestyle="--", alpha=0.5, label="Start")
    axes[1].axhline(y=velocity[-1], color="m", linestyle="--", alpha=0.5, label="End")
    axes[1].legend(loc="upper right", fontsize=8)

    # Plot displacement
    axes[2].plot(time_ms, displacement, "r-", linewidth=0.5)
    axes[2].set_ylabel("Displacement")
    axes[2].set_xlabel("Time (ms)")
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(y=0, color="k", linewidth=0.5)

    # Mark displacement endpoints
    axes[2].axhline(
        y=displacement[0], color="b", linestyle="--", alpha=0.5, label="Start"
    )
    axes[2].axhline(
        y=displacement[-1], color="c", linestyle="--", alpha=0.5, label="End"
    )
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_analysis_summary(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    intervals: Dict[str, Any],
    irms: npt.NDArray[np.floating[Any]],
    validation_results: Dict[str, Any],
    figsize: Tuple[float, float] = (14, 10),
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Comprehensive multi-panel analysis summary plot.

    Creates a figure with multiple panels showing:
        - Signal with interval markers
        - Instantaneous RMS (linear and dB)
        - Summary text with validation status

    Args:
        signal: Signal array to plot.
        sample_rate: Sample rate in Hz.
        intervals: Dict with interval information.
        irms: Instantaneous RMS array.
        validation_results: Dict with validation status.
        figsize: Figure size in inches.
        output_path: Optional path to save figure.

    Returns:
        Matplotlib figure object.
    """
    time = np.arange(len(signal)) / sample_rate
    time_ms = time * 1000

    fig = plt.figure(figsize=figsize)

    # Create grid: 3 rows, signal/intervals takes 2 columns, IRMS takes 1
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.3, wspace=0.3)

    # Panel 1: Signal with intervals (spans both columns)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(time_ms, signal, "b-", linewidth=0.5, label="Signal")

    # Add interval markers
    t_e_start_idx = intervals.get("t_e_start_idx")
    t_e_end_idx = intervals.get("t_e_end_idx")
    t_E_start_idx = intervals.get("t_E_start_idx")
    t_E_end_idx = intervals.get("t_E_end_idx")

    if t_e_start_idx is not None:
        ax1.axvline(
            time_ms[min(t_e_start_idx, len(signal) - 1)],
            color="g",
            linestyle="--",
            linewidth=1.5,
        )
    if t_e_end_idx is not None:
        ax1.axvline(
            time_ms[min(t_e_end_idx, len(signal) - 1)],
            color="g",
            linestyle="-.",
            linewidth=1.5,
        )
    if t_E_start_idx is not None and t_E_end_idx is not None:
        ax1.axvspan(
            time_ms[min(t_E_start_idx, len(signal) - 1)],
            time_ms[min(t_E_end_idx, len(signal) - 1)],
            alpha=0.3,
            color="orange",
        )

    ax1.set_ylabel("Amplitude")
    ax1.set_title("Shock Pulse Analysis Summary")
    ax1.grid(True, alpha=0.3)

    # Panel 2: IRMS linear
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(time_ms, irms, "r-", linewidth=0.8)
    ax2.set_ylabel("IRMS")
    ax2.set_xlabel("Time (ms)")
    ax2.grid(True, alpha=0.3)

    # Panel 3: IRMS dB
    ax3 = fig.add_subplot(gs[1, 1])
    irms_safe = np.maximum(irms, np.finfo(float).eps)
    irms_peak = np.max(irms_safe)
    irms_db = 20 * np.log10(irms_safe / irms_peak)
    ax3.plot(time_ms, irms_db, "g-", linewidth=0.8)
    ax3.set_ylabel("IRMS (dB)")
    ax3.set_xlabel("Time (ms)")
    ax3.set_ylim([-60, 5])
    ax3.axhline(y=-20, color="r", linestyle="--", alpha=0.7)
    ax3.grid(True, alpha=0.3)

    # Panel 4: Summary text
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis("off")

    # Build summary text
    t_pre = intervals.get("t_pre", 0)
    t_e = intervals.get("t_e", 0)
    t_E = intervals.get("t_E", 0)
    t_post = intervals.get("t_post", 0)
    peak_amp = intervals.get("peak_amplitude", 0)

    vel_valid = validation_results.get("velocity_valid", "N/A")
    disp_valid = validation_results.get("displacement_valid", "N/A")

    summary_text = (
        f"Time Intervals:\n"
        f"  T_pre = {t_pre*1000:.2f} ms    T_e = {t_e*1000:.2f} ms    "
        f"T_E = {t_E*1000:.2f} ms    T_post = {t_post*1000:.2f} ms\n\n"
        f"Peak Amplitude: {peak_amp:.2f}\n\n"
        f"Validation:\n"
        f"  Velocity: {'PASS' if vel_valid else 'FAIL'}    "
        f"Displacement: {'PASS' if disp_valid else 'FAIL'}"
    )

    ax4.text(
        0.5,
        0.5,
        summary_text,
        transform=ax4.transAxes,
        fontsize=10,
        verticalalignment="center",
        horizontalalignment="center",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig
