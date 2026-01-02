"""Tests for plotting module."""

import unittest

import numpy as np

from shock_pulse_analysis.utils.plotting import plot_shock_analysis


class TestPlotShockAnalysis(unittest.TestCase):
    """Tests for plot_shock_analysis function."""

    def setUp(self):
        """Set up test fixtures."""
        # Create simple test signal
        self.time = np.linspace(-0.05, 0.5, 1000)
        self.signal = np.zeros_like(self.time)
        # Add a simple shock pulse
        shock_mask = (self.time >= 0) & (self.time <= 0.2)
        self.signal[shock_mask] = 10 * np.sin(50 * np.pi * self.time[shock_mask])
        self.signal *= np.exp(-5 * np.maximum(self.time, 0))

        # Create mock results dict
        self.results = {
            "t_pre": (-0.05, 0.0),
            "t_e": (0.0, 0.3),
            "t_E": (0.01, 0.1),
            "t_post": (0.3, 0.5),
            "noise_floor_rms": 0.1,
            "peak_amplitude": 8.0,
            "peak_time": 0.02,
            "crest_factor": 3.0,
        }

    def test_returns_figure(self):
        """Function returns a matplotlib Figure."""
        fig = plot_shock_analysis(self.signal, self.time, self.results)
        import matplotlib.figure

        self.assertIsInstance(fig, matplotlib.figure.Figure)

    def test_default_two_subplots(self):
        """Default creates two subplots (full and zoom)."""
        fig = plot_shock_analysis(self.signal, self.time, self.results)
        self.assertEqual(len(fig.axes), 2)

    def test_show_zoom_false_single_subplot(self):
        """show_zoom=False creates single subplot."""
        fig = plot_shock_analysis(self.signal, self.time, self.results, show_zoom=False)
        self.assertEqual(len(fig.axes), 1)

    def test_custom_figsize(self):
        """Custom figsize is applied."""
        fig = plot_shock_analysis(self.signal, self.time, self.results, figsize=(10, 5))
        width, height = fig.get_size_inches()
        self.assertEqual(width, 10)
        self.assertEqual(height, 5)

    def test_accepts_numpy_arrays(self):
        """Accepts numpy arrays for signal and time."""
        fig = plot_shock_analysis(self.signal, self.time, self.results)
        self.assertIsNotNone(fig)

    def test_accepts_lists(self):
        """Accepts lists for signal and time."""
        fig = plot_shock_analysis(list(self.signal), list(self.time), self.results)
        self.assertIsNotNone(fig)


if __name__ == "__main__":
    unittest.main()
