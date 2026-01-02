"""
Tests for plotting utility module.
"""

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


class TestPlotSignalOverview(unittest.TestCase):
    """Tests for plot_signal_overview function."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.sample_rate = 10000.0
        self.duration = 0.1
        n_samples = int(self.duration * self.sample_rate)
        self.time = np.arange(n_samples) / self.sample_rate
        self.signal = (
            100 * np.exp(-50 * self.time) * np.sin(2 * np.pi * 500 * self.time)
        )

    def tearDown(self):
        """Clean up matplotlib figures."""
        plt.close("all")

    def test_creates_figure(self):
        """Test plot_signal_overview returns a matplotlib figure."""
        from shock_pulse_analysis.utils.plotting import plot_signal_overview

        fig = plot_signal_overview(self.signal, self.sample_rate)
        self.assertIsInstance(fig, plt.Figure)

    def test_creates_figure_with_custom_title(self):
        """Test plot with custom title."""
        from shock_pulse_analysis.utils.plotting import plot_signal_overview

        fig = plot_signal_overview(
            self.signal, self.sample_rate, title="My Custom Title"
        )
        self.assertIsInstance(fig, plt.Figure)
        axes = fig.get_axes()
        self.assertTrue(any("My Custom Title" in ax.get_title() for ax in axes))

    def test_creates_figure_with_time_array(self):
        """Test plot with explicit time array."""
        from shock_pulse_analysis.utils.plotting import plot_signal_overview

        fig = plot_signal_overview(self.signal, self.sample_rate, time=self.time)
        self.assertIsInstance(fig, plt.Figure)

    def test_saves_to_file(self):
        """Test saving figure to file."""
        from shock_pulse_analysis.utils.plotting import plot_signal_overview

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_plot.png"
            _ = plot_signal_overview(
                self.signal, self.sample_rate, output_path=output_path
            )
            self.assertTrue(output_path.exists())

    def test_figure_has_axes(self):
        """Test figure has at least one axes."""
        from shock_pulse_analysis.utils.plotting import plot_signal_overview

        fig = plot_signal_overview(self.signal, self.sample_rate)
        self.assertGreater(len(fig.get_axes()), 0)

    def test_custom_figsize(self):
        """Test custom figure size."""
        from shock_pulse_analysis.utils.plotting import plot_signal_overview

        figsize = (8, 3)
        fig = plot_signal_overview(self.signal, self.sample_rate, figsize=figsize)
        actual_size = fig.get_size_inches()
        np.testing.assert_array_almost_equal(actual_size, figsize)


class TestPlotInstantaneousRMS(unittest.TestCase):
    """Tests for plot_instantaneous_rms function."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.sample_rate = 10000.0
        self.duration = 0.1
        n_samples = int(self.duration * self.sample_rate)
        self.time = np.arange(n_samples) / self.sample_rate
        self.signal = (
            100 * np.exp(-50 * self.time) * np.sin(2 * np.pi * 500 * self.time)
        )
        self.irms = np.abs(100 * np.exp(-50 * self.time))

    def tearDown(self):
        """Clean up matplotlib figures."""
        plt.close("all")

    def test_creates_figure(self):
        """Test plot_instantaneous_rms returns a matplotlib figure."""
        from shock_pulse_analysis.utils.plotting import plot_instantaneous_rms

        fig = plot_instantaneous_rms(self.signal, self.irms, self.sample_rate)
        self.assertIsInstance(fig, plt.Figure)

    def test_creates_multiple_subplots(self):
        """Test figure has multiple subplots when show_db=True."""
        from shock_pulse_analysis.utils.plotting import plot_instantaneous_rms

        fig = plot_instantaneous_rms(
            self.signal, self.irms, self.sample_rate, show_db=True
        )
        self.assertGreaterEqual(len(fig.get_axes()), 2)

    def test_without_db_plot(self):
        """Test figure without dB subplot."""
        from shock_pulse_analysis.utils.plotting import plot_instantaneous_rms

        fig = plot_instantaneous_rms(
            self.signal, self.irms, self.sample_rate, show_db=False
        )
        self.assertIsInstance(fig, plt.Figure)

    def test_saves_to_file(self):
        """Test saving figure to file."""
        from shock_pulse_analysis.utils.plotting import plot_instantaneous_rms

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "irms_plot.png"
            _ = plot_instantaneous_rms(
                self.signal, self.irms, self.sample_rate, output_path=output_path
            )
            self.assertTrue(output_path.exists())

    def test_with_threshold(self):
        """Test plot with threshold line."""
        from shock_pulse_analysis.utils.plotting import plot_instantaneous_rms

        fig = plot_instantaneous_rms(
            self.signal, self.irms, self.sample_rate, threshold_db=-20.0
        )
        self.assertIsInstance(fig, plt.Figure)

    def test_without_threshold(self):
        """Test plot without threshold line."""
        from shock_pulse_analysis.utils.plotting import plot_instantaneous_rms

        fig = plot_instantaneous_rms(
            self.signal, self.irms, self.sample_rate, threshold_db=None
        )
        self.assertIsInstance(fig, plt.Figure)


class TestPlotAllIntervals(unittest.TestCase):
    """Tests for plot_all_intervals function."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.sample_rate = 10000.0
        self.duration = 0.2
        n_samples = int(self.duration * self.sample_rate)
        self.time = np.arange(n_samples) / self.sample_rate

        t_onset = 0.05
        t_end = 0.12
        shock_mask = (self.time >= t_onset) & (self.time < t_end)
        self.signal = np.zeros(n_samples)
        shock_time = self.time[shock_mask] - t_onset
        self.signal[shock_mask] = (
            100 * np.exp(-30 * shock_time) * np.sin(2 * np.pi * 500 * shock_time)
        )
        self.signal += 0.1 * np.random.randn(n_samples)

        self.intervals = {
            "t_pre": 0.05,
            "t_e": 0.07,
            "t_E": 0.03,
            "t_post": 0.08,
            "t_pre_end_idx": 500,
            "t_e_start_idx": 500,
            "t_e_end_idx": 1200,
            "t_E_start_idx": 500,
            "t_E_end_idx": 800,
            "peak_amplitude": 100.0,
            "crest_factor": 4.0,
        }

    def tearDown(self):
        """Clean up matplotlib figures."""
        plt.close("all")

    def test_creates_figure(self):
        """Test plot_all_intervals returns a matplotlib figure."""
        from shock_pulse_analysis.utils.plotting import plot_all_intervals

        fig = plot_all_intervals(self.signal, self.sample_rate, self.intervals)
        self.assertIsInstance(fig, plt.Figure)

    def test_saves_to_file(self):
        """Test saving figure to file."""
        from shock_pulse_analysis.utils.plotting import plot_all_intervals

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "intervals_plot.png"
            _ = plot_all_intervals(
                self.signal, self.sample_rate, self.intervals, output_path=output_path
            )
            self.assertTrue(output_path.exists())

    def test_custom_figsize(self):
        """Test custom figure size."""
        from shock_pulse_analysis.utils.plotting import plot_all_intervals

        figsize = (10, 5)
        fig = plot_all_intervals(
            self.signal, self.sample_rate, self.intervals, figsize=figsize
        )
        actual_size = fig.get_size_inches()
        np.testing.assert_array_almost_equal(actual_size, figsize)

    def test_figure_has_legend(self):
        """Test figure has a legend."""
        from shock_pulse_analysis.utils.plotting import plot_all_intervals

        fig = plot_all_intervals(self.signal, self.sample_rate, self.intervals)
        ax = fig.get_axes()[0]
        legend = ax.get_legend()
        self.assertIsNotNone(legend)

    def test_with_minimal_intervals(self):
        """Test with minimal interval information."""
        from shock_pulse_analysis.utils.plotting import plot_all_intervals

        minimal_intervals = {"t_pre": 0.05, "t_e": 0.07}
        fig = plot_all_intervals(self.signal, self.sample_rate, minimal_intervals)
        self.assertIsInstance(fig, plt.Figure)


class TestPlotValidationResults(unittest.TestCase):
    """Tests for plot_validation_results function."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.sample_rate = 10000.0
        self.duration = 0.1
        n_samples = int(self.duration * self.sample_rate)
        self.time = np.arange(n_samples) / self.sample_rate

        self.acceleration = (
            100 * np.exp(-50 * self.time) * np.sin(2 * np.pi * 500 * self.time)
        )
        self.velocity = np.cumsum(self.acceleration) / self.sample_rate
        self.displacement = np.cumsum(self.velocity) / self.sample_rate

    def tearDown(self):
        """Clean up matplotlib figures."""
        plt.close("all")

    def test_creates_figure(self):
        """Test plot_validation_results returns a matplotlib figure."""
        from shock_pulse_analysis.utils.plotting import plot_validation_results

        fig = plot_validation_results(
            self.acceleration, self.velocity, self.displacement, self.sample_rate
        )
        self.assertIsInstance(fig, plt.Figure)

    def test_creates_three_subplots(self):
        """Test figure has three subplots."""
        from shock_pulse_analysis.utils.plotting import plot_validation_results

        fig = plot_validation_results(
            self.acceleration, self.velocity, self.displacement, self.sample_rate
        )
        self.assertEqual(len(fig.get_axes()), 3)

    def test_saves_to_file(self):
        """Test saving figure to file."""
        from shock_pulse_analysis.utils.plotting import plot_validation_results

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "validation_plot.png"
            _ = plot_validation_results(
                self.acceleration,
                self.velocity,
                self.displacement,
                self.sample_rate,
                output_path=output_path,
            )
            self.assertTrue(output_path.exists())

    def test_custom_figsize(self):
        """Test custom figure size."""
        from shock_pulse_analysis.utils.plotting import plot_validation_results

        figsize = (10, 8)
        fig = plot_validation_results(
            self.acceleration,
            self.velocity,
            self.displacement,
            self.sample_rate,
            figsize=figsize,
        )
        actual_size = fig.get_size_inches()
        np.testing.assert_array_almost_equal(actual_size, figsize)

    def test_subplots_have_labels(self):
        """Test each subplot has axis labels."""
        from shock_pulse_analysis.utils.plotting import plot_validation_results

        fig = plot_validation_results(
            self.acceleration, self.velocity, self.displacement, self.sample_rate
        )
        for ax in fig.get_axes():
            self.assertTrue(ax.get_xlabel() or ax.get_ylabel())


class TestPlotAnalysisSummary(unittest.TestCase):
    """Tests for plot_analysis_summary function."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.sample_rate = 10000.0
        self.duration = 0.2
        n_samples = int(self.duration * self.sample_rate)
        self.time = np.arange(n_samples) / self.sample_rate

        t_onset = 0.05
        t_end = 0.12
        shock_mask = (self.time >= t_onset) & (self.time < t_end)
        self.signal = np.zeros(n_samples)
        shock_time = self.time[shock_mask] - t_onset
        self.signal[shock_mask] = (
            100 * np.exp(-30 * shock_time) * np.sin(2 * np.pi * 500 * shock_time)
        )
        self.signal += 0.1 * np.random.randn(n_samples)

        self.irms = np.abs(self.signal) * 0.707

        self.intervals = {
            "t_pre": 0.05,
            "t_e": 0.07,
            "t_E": 0.03,
            "t_post": 0.08,
            "t_pre_end_idx": 500,
            "t_e_start_idx": 500,
            "t_e_end_idx": 1200,
            "t_E_start_idx": 500,
            "t_E_end_idx": 800,
            "peak_amplitude": 100.0,
        }

        self.validation_results = {
            "velocity_valid": True,
            "displacement_valid": True,
            "signal_valid": True,
        }

    def tearDown(self):
        """Clean up matplotlib figures."""
        plt.close("all")

    def test_creates_figure(self):
        """Test plot_analysis_summary returns a matplotlib figure."""
        from shock_pulse_analysis.utils.plotting import plot_analysis_summary

        fig = plot_analysis_summary(
            self.signal,
            self.sample_rate,
            self.intervals,
            self.irms,
            self.validation_results,
        )
        self.assertIsInstance(fig, plt.Figure)

    def test_saves_to_file(self):
        """Test saving figure to file."""
        from shock_pulse_analysis.utils.plotting import plot_analysis_summary

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "summary_plot.png"
            _ = plot_analysis_summary(
                self.signal,
                self.sample_rate,
                self.intervals,
                self.irms,
                self.validation_results,
                output_path=output_path,
            )
            self.assertTrue(output_path.exists())

    def test_has_multiple_panels(self):
        """Test figure has multiple panels."""
        from shock_pulse_analysis.utils.plotting import plot_analysis_summary

        fig = plot_analysis_summary(
            self.signal,
            self.sample_rate,
            self.intervals,
            self.irms,
            self.validation_results,
        )
        self.assertGreaterEqual(len(fig.get_axes()), 2)


if __name__ == "__main__":
    unittest.main()
