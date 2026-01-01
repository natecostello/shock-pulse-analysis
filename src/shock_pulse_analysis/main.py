"""
Main API module for shock pulse analysis.

This module provides the primary interface for analyzing shock pulse time series
data to identify temporal features per MIL-STD-810H Method 516.8.

Classes:
    ShockPulseAnalyzer: Main class for performing shock pulse analysis.
    AnalysisResults: Data class containing analysis results.
    AnalysisConfig: Configuration options for analysis.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

import numpy as np
import numpy.typing as npt
import pandas as pd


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
        # TODO: Implement full analysis pipeline
        raise NotImplementedError("Analysis pipeline not yet implemented")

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
        # TODO: Implement report generation
        raise NotImplementedError("Report generation not yet implemented")

    def plot_results(
        self,
        signal: npt.NDArray[np.floating[Any]],
        sample_rate: float,
        results: AnalysisResults,
        output_path: Optional[str] = None,
    ) -> Any:
        """Generate visualization plots for analysis results.

        Args:
            signal: Original signal data.
            sample_rate: Sample rate in Hz.
            results: Analysis results to visualize.
            output_path: Optional path to save figure. If None, returns figure.

        Returns:
            Matplotlib figure object.
        """
        # TODO: Implement plotting
        raise NotImplementedError("Plotting not yet implemented")
