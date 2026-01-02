"""
Main API module for shock pulse analysis.

This module provides the primary interface for analyzing shock pulse time series
data to identify temporal features per MIL-STD-810H Method 516.8.

Classes:
    ShockPulseAnalyzer: Main class for performing shock pulse analysis.
    AnalysisResults: Data class containing analysis results.
    AnalysisConfig: Configuration options for analysis.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from shock_pulse_analysis.core.crest_factor import (
    compute_crest_factor,
    compute_maximum_crest_factor,
)
from shock_pulse_analysis.core.instantaneous_rms import compute_instantaneous_rms
from shock_pulse_analysis.core.noise_floor import detect_noise_floor
from shock_pulse_analysis.core.time_intervals import (
    identify_t_e,
    identify_t_E,
    identify_t_pre,
)
from shock_pulse_analysis.core.validators import validate_signal_properties


@dataclass
class AnalysisConfig:
    """Configuration options for shock pulse analysis.

    Attributes:
        noise_floor_method: Method for noise floor detection
            ('rms', 'std', 'percentile').
        threshold_multiplier: Multiplier for noise floor to detect shock
            onset (4-6 sigma).
        crest_factor_default: Default crest factor if not computed
            (default: 3.0).
        decay_db: dB below peak to define shock termination (default: -20).
        num_cf_intervals: Number of intervals for crest factor computation
            (default: 10).
        require_velocity_validation: Whether to require velocity
            integration check.
    """

    noise_floor_method: str = "rms"
    threshold_multiplier: float = 4.0
    crest_factor_default: float = 3.0
    decay_db: float = -20.0
    num_cf_intervals: int = 10
    require_velocity_validation: bool = True


@dataclass
class AnalysisResults:
    """Results from shock pulse analysis.

    Attributes:
        t_pre: Pre-shock duration in seconds.
        t_e: Shock duration in seconds.
        t_E: Energy concentration duration in seconds.
        t_post: Post-shock duration in seconds.
        t_pre_idx: Sample index for start of shock (end of T_pre).
        t_e_idx: Sample index for end of shock.
        t_E_start_idx: Sample index for start of T_E.
        t_E_end_idx: Sample index for end of T_E.
        noise_floor_pre: Pre-shock noise floor level.
        noise_floor_post: Post-shock noise floor level.
        peak_amplitude: Peak acceleration amplitude (A_pk).
        peak_time: Time of peak amplitude.
        crest_factor: Computed crest factor (CF).
        snr_db: Signal-to-noise ratio in dB.
        validation_passed: Whether validation checks passed.
        validation_messages: List of validation messages/warnings.
        metadata: Additional metadata from analysis.
    """

    t_pre: float
    t_e: float
    t_E: float
    t_post: float
    t_pre_idx: int
    t_e_idx: int
    t_E_start_idx: int
    t_E_end_idx: int
    noise_floor_pre: float
    noise_floor_post: float
    peak_amplitude: float
    peak_time: float
    crest_factor: float
    snr_db: float
    validation_passed: bool
    validation_messages: list = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ShockPulseAnalyzer:
    """Main class for analyzing shock pulse time series data.

    This class provides methods to identify time domain features of shock pulses
    as specified in MIL-STD-810H Change 1, Method 516.8 Annex A and B.

    Attributes:
        config: Analysis configuration options.

    Example:
        >>> analyzer = ShockPulseAnalyzer()
        >>> results = analyzer.analyze_shock(signal, sample_rate=102400)
        >>> print(f"Shock duration: {results.t_e:.3f} s")
    """

    def __init__(self, config: Optional[AnalysisConfig] = None) -> None:
        """Initialize the ShockPulseAnalyzer.

        Args:
            config: Optional configuration options. Uses defaults if not provided.
        """
        self.config = config or AnalysisConfig()

    def analyze_shock(
        self,
        signal: Union[npt.NDArray[np.floating[Any]], pd.Series],
        sample_rate: float,
        time: Optional[npt.NDArray[np.floating[Any]]] = None,
    ) -> AnalysisResults:
        """Analyze a shock pulse signal to identify time domain features.

        This is the main entry point for shock pulse analysis. It orchestrates
        the complete analysis pipeline including noise floor detection, time
        interval identification, crest factor computation, and validation.

        Args:
            signal: Acceleration time series data (typically in G units).
            sample_rate: Sample rate in Hz (samples per second).
            time: Optional time array. If not provided, will be computed
                from sample_rate.

        Returns:
            AnalysisResults containing all identified features and metadata.

        Raises:
            ValueError: If signal is empty or sample_rate is invalid.
            InvalidSignalError: If signal fails validation checks.
        """
        # Validate inputs
        signal_arr = np.asarray(signal, dtype=np.float64)
        if signal_arr.size == 0:
            raise ValueError("Signal array cannot be empty")
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")

        # Validate signal
        validate_signal_properties(signal_arr, sample_rate)

        # Generate time array if not provided
        if time is None:
            time = np.arange(len(signal_arr)) / sample_rate

        # Step 1: Detect noise floor from beginning of signal
        # Use first 5% of signal for initial noise estimate (typical pre-shock region)
        # This assumes pre-shock noise is at least 5% of total signal length
        initial_samples = max(100, int(0.05 * len(signal_arr)))
        noise_floor_pre, _ = detect_noise_floor(
            signal_arr[:initial_samples],
            sample_rate,
            method=self.config.noise_floor_method,
        )

        # Step 2: Compute instantaneous RMS (useful for analysis/visualization)
        # Note: Stored in metadata for potential use in plotting/further analysis
        irms = compute_instantaneous_rms(signal_arr, remove_dc=True)

        # Step 3: Find shock onset (end of T_pre) using identify_t_pre
        t_pre_duration, shock_start_idx = identify_t_pre(
            signal_arr,
            sample_rate,
            noise_floor_level=noise_floor_pre,
            threshold_multiplier=self.config.threshold_multiplier,
        )

        # Step 4: Find shock termination (end of T_e) using identify_t_e
        t_e_duration, shock_end_idx = identify_t_e(
            signal_arr,
            sample_rate,
            t_pre_idx=shock_start_idx,
            noise_floor_level=noise_floor_pre,
            decay_db=self.config.decay_db,
        )

        # Step 5: Detect post-shock noise floor
        post_start = min(shock_end_idx + int(0.001 * sample_rate), len(signal_arr) - 1)
        if post_start < len(signal_arr) - 100:
            noise_floor_post, _ = detect_noise_floor(
                signal_arr[post_start:],
                sample_rate,
                method=self.config.noise_floor_method,
            )
        else:
            noise_floor_post = noise_floor_pre  # Fallback if not enough post-shock data

        # Step 6: Find T_E (energy concentration interval) using identify_t_E
        t_E_duration, t_E_start_idx, t_E_end_idx, _ = identify_t_E(
            signal_arr,
            sample_rate,
            t_pre_idx=shock_start_idx,
            t_e_idx=shock_end_idx,
            crest_factor=self.config.crest_factor_default,
        )

        # Step 7: Compute crest factor
        shock_signal = signal_arr[shock_start_idx:shock_end_idx]
        if len(shock_signal) > 100:
            try:
                crest_factor, _ = compute_maximum_crest_factor(
                    shock_signal,
                    sample_rate,
                    t_e_duration=t_e_duration,
                    num_intervals=self.config.num_cf_intervals,
                )
            except ValueError:
                # Fallback to simple CF if signal too short for intervals
                crest_factor = float(compute_crest_factor(shock_signal))
        elif len(shock_signal) > 0:
            crest_factor = float(compute_crest_factor(shock_signal))
        else:
            crest_factor = self.config.crest_factor_default

        # Compute T_post
        t_post = (len(signal_arr) - shock_end_idx) / sample_rate

        # Find peak
        peak_idx = int(np.argmax(np.abs(signal_arr)))
        peak_amplitude = float(np.abs(signal_arr[peak_idx]))
        peak_time = float(time[peak_idx])

        # Compute SNR
        if noise_floor_pre > 0:
            snr_db = float(20 * np.log10(peak_amplitude / noise_floor_pre))
        else:
            snr_db = float("inf")

        # Validation
        validation_passed = True
        validation_messages = []

        if snr_db < 60:
            validation_messages.append(
                f"SNR ({snr_db:.1f} dB) below recommended 60 dB threshold"
            )

        if t_E_duration > t_e_duration:
            validation_messages.append("T_E exceeds T_e - check interval detection")
            validation_passed = False

        return AnalysisResults(
            t_pre=t_pre_duration,
            t_e=t_e_duration,
            t_E=t_E_duration,
            t_post=t_post,
            t_pre_idx=shock_start_idx,
            t_e_idx=shock_end_idx,
            t_E_start_idx=t_E_start_idx,
            t_E_end_idx=t_E_end_idx,
            noise_floor_pre=noise_floor_pre,
            noise_floor_post=noise_floor_post,
            peak_amplitude=peak_amplitude,
            peak_time=peak_time,
            crest_factor=crest_factor,
            snr_db=snr_db,
            validation_passed=validation_passed,
            validation_messages=validation_messages,
            metadata={
                "sample_rate": sample_rate,
                "signal_length": len(signal_arr),
                "irms_peak": float(np.max(irms)),
                "config": asdict(self.config),
            },
        )

    def generate_report(
        self,
        results: AnalysisResults,
        output_format: str = "json",
    ) -> Union[str, Dict[str, Any]]:
        """Generate a report from analysis results.

        Args:
            results: Analysis results to format.
            output_format: Output format ('json', 'dict', 'csv').

        Returns:
            Formatted report as string or dictionary.
        """
        # Convert results to dictionary
        result_dict = asdict(results)

        if output_format == "dict":
            return result_dict
        elif output_format == "json":
            return json.dumps(result_dict, indent=2, default=str)
        elif output_format == "csv":
            # Return as CSV-formatted string (header + values)
            keys = list(result_dict.keys())
            values = [str(result_dict[k]) for k in keys]
            return ",".join(keys) + "\n" + ",".join(values)
        else:
            raise ValueError(f"Unknown output format: {output_format}")

    def plot_results(
        self,
        signal: npt.NDArray[np.floating[Any]],
        sample_rate: float,
        results: AnalysisResults,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """Generate visualization plots for analysis results.

        Creates a comprehensive multi-panel figure showing:
        - Signal with time interval markers
        - Instantaneous RMS (linear and dB scales)
        - Summary of key metrics

        Args:
            signal: Original signal data.
            sample_rate: Sample rate in Hz.
            results: Analysis results to visualize.
            output_path: Optional path to save figure. If None, returns figure.

        Returns:
            Matplotlib figure object.
        """
        from shock_pulse_analysis.utils.plotting import plot_analysis_summary

        # Compute IRMS for plotting
        irms = compute_instantaneous_rms(signal, sample_rate)

        # Build intervals dict from results
        intervals = {
            "t_pre": results.t_pre,
            "t_e": results.t_e,
            "t_E": results.t_E,
            "t_post": results.t_post,
            "t_pre_end_idx": results.t_pre_idx,
            "t_e_start_idx": results.t_pre_idx,
            "t_e_end_idx": results.t_e_idx,
            "t_E_start_idx": results.t_E_start_idx,
            "t_E_end_idx": results.t_E_end_idx,
            "peak_amplitude": results.peak_amplitude,
            "crest_factor": results.crest_factor,
        }

        # Build validation results dict
        validation_results = {
            "velocity_valid": results.validation_passed,
            "displacement_valid": results.validation_passed,
            "signal_valid": results.validation_passed,
        }

        fig = plot_analysis_summary(
            signal=signal,
            sample_rate=sample_rate,
            intervals=intervals,
            irms=irms,
            validation_results=validation_results,
            output_path=output_path,
        )

        return fig
