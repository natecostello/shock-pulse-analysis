"""
Plotting utilities for shock pulse analysis.

This module provides visualization functions for shock analysis results.
"""

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def plot_shock_analysis(
    signal: np.ndarray,
    time: np.ndarray,
    results: dict,
    figsize: tuple = (14, 8),
    show_zoom: bool = True,
):
    """
    Generate visualization of shock analysis results.

    Creates a figure with the time history plot annotated with
    T_pre, T_e, T_E, and T_post regions.

    Parameters
    ----------
    signal : np.ndarray
        Measurement values (e.g., acceleration in G).
    time : np.ndarray
        Corresponding time values in seconds.
    results : dict
        Results dictionary from analyze_shock() or individual functions.
        Expected keys: 't_pre', 't_e', 't_E', 't_post', 'noise_floor_rms',
        'peak_amplitude', 'peak_time', 'crest_factor'.
    figsize : tuple, optional
        Figure size (width, height) in inches. Default (14, 8).
    show_zoom : bool, optional
        If True, show a second subplot zoomed on the shock region.
        Default True.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.

    Raises
    ------
    ImportError
        If matplotlib is not installed.

    Notes
    -----
    The plot includes:
    - Time history with T_pre, T_e, T_E, T_post regions shaded
    - Noise floor threshold line
    - A_pk/CF threshold line
    - Peak amplitude marker
    """
    if plt is None:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install it with: pip install matplotlib"
        )

    signal = np.asarray(signal)
    time = np.asarray(time)

    # Extract interval boundaries from results
    t_pre_start, t_pre_end = results["t_pre"]
    t_e_start, t_e_end = results["t_e"]
    t_E_start, t_E_end = results["t_E"]
    t_post_start, t_post_end = results["t_post"]

    # Compute durations
    t_e_duration = t_e_end - t_e_start
    t_E_duration = t_E_end - t_E_start

    # Extract other values
    peak_amplitude = results["peak_amplitude"]
    peak_time = results["peak_time"]
    crest_factor = results["crest_factor"]
    noise_rms = results["noise_floor_rms"]
    t_E_threshold = peak_amplitude / crest_factor

    # Create figure
    n_rows = 2 if show_zoom else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=figsize)
    if not show_zoom:
        axes = [axes]

    # ============ TOP PLOT: Full signal with regions ============
    ax = axes[0]
    ax.plot(time, signal, "b-", linewidth=0.3, alpha=0.8)

    # Shade regions with different colors
    ax.axvspan(
        t_pre_start,
        t_pre_end,
        alpha=0.2,
        color="gray",
        label=f"T_pre [{t_pre_start:.2f}, {t_pre_end:.3f}] s",
    )
    ax.axvspan(
        t_e_start,
        t_e_end,
        alpha=0.15,
        color="blue",
        label=f"T_e [{t_e_start:.3f}, {t_e_end:.3f}] s "
        f"(duration={t_e_duration:.3f} s)",
    )
    ax.axvspan(
        t_E_start,
        t_E_end,
        alpha=0.3,
        color="red",
        label=f"T_E [{t_E_start:.3f}, {t_E_end:.3f}] s "
        f"(duration={t_E_duration:.3f} s)",
    )
    ax.axvspan(
        t_post_start,
        t_post_end,
        alpha=0.15,
        color="green",
        label=f"T_post [{t_post_start:.3f}, {t_post_end:.2f}] s",
    )

    # Mark shock onset and T_E start
    ax.axvline(
        x=t_e_start,
        color="black",
        linestyle="-",
        linewidth=2,
        label=f"T_e start: {t_e_start:.3f} s",
    )
    ax.axvline(
        x=t_E_start,
        color="red",
        linestyle="-",
        linewidth=1.5,
        alpha=0.8,
        label=f"T_E start: {t_E_start:.3f} s",
    )

    # Mark peak
    ax.plot(
        peak_time,
        peak_amplitude,
        "r*",
        markersize=15,
        label=f"Peak: {peak_amplitude:.1f} G @ {peak_time:.3f} s",
    )

    # Horizontal lines for thresholds
    ax.axhline(
        y=noise_rms,
        color="gray",
        linestyle=":",
        alpha=0.7,
        label=f"Noise RMS: {noise_rms:.3f} G",
    )
    ax.axhline(y=-noise_rms, color="gray", linestyle=":", alpha=0.7)

    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Acceleration (G)", fontsize=12)
    ax.set_title(
        "MIL-STD-810H Shock Pulse Analysis - All Features Labeled", fontsize=14
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([t_pre_start - 0.02, t_post_end + 0.02])

    # ============ BOTTOM PLOT: Zoom on shock region ============
    if show_zoom:
        ax = axes[1]
        ax.plot(time, signal, "b-", linewidth=0.5, alpha=0.8)

        # Shade T_e and T_E
        ax.axvspan(
            t_e_start, t_e_end, alpha=0.1, color="blue", label="T_e (shock duration)"
        )
        ax.axvspan(
            t_E_start,
            t_E_end,
            alpha=0.3,
            color="red",
            label="T_E (energy concentration)",
        )

        # Mark thresholds
        ax.axhline(
            y=t_E_threshold,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"A_pk/CF = {t_E_threshold:.1f} G",
        )
        ax.axhline(y=-t_E_threshold, color="red", linestyle="--", linewidth=1.5)

        # Mark starts and ends
        ax.axvline(
            x=t_e_start,
            color="black",
            linestyle="-",
            linewidth=2,
            label=f"T_e start: {t_e_start:.3f} s",
        )
        ax.axvline(
            x=t_E_start,
            color="red",
            linestyle="-",
            linewidth=2,
            label=f"T_E start: {t_E_start:.3f} s",
        )
        ax.axvline(
            x=t_E_end,
            color="red",
            linestyle=":",
            linewidth=2,
            label=f"T_E end: {t_E_end:.3f} s",
        )
        ax.axvline(
            x=t_e_end,
            color="blue",
            linestyle=":",
            linewidth=2,
            label=f"T_e end: {t_e_end:.3f} s",
        )

        # Mark peak
        ax.plot(
            peak_time,
            peak_amplitude,
            "r*",
            markersize=15,
            label=f"A_pk = {peak_amplitude:.1f} G",
        )

        ax.set_xlabel("Time (s)", fontsize=12)
        ax.set_ylabel("Acceleration (G)", fontsize=12)
        ax.set_title(
            f"Zoom: Shock Region | T_E is subset within T_e | CF = {crest_factor:.2f}",
            fontsize=14,
        )
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)

        # Zoom to show T_E region with some margin
        zoom_start = t_e_start - 0.02
        zoom_end = min(t_E_end + (t_E_duration * 0.5), t_e_end)
        ax.set_xlim([zoom_start, zoom_end])

    plt.tight_layout()
    return fig
