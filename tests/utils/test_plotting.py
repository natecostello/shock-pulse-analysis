"""
Tests for plotting utility module.
"""

import unittest

import numpy as np


class TestPlotSignalOverview(unittest.TestCase):
    """Tests for plot_signal_overview function."""

    def test_not_implemented(self):
        """Test plot_signal_overview raises NotImplementedError."""
        from shock_pulse_analysis.utils.plotting import plot_signal_overview

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            plot_signal_overview(signal, sample_rate=102400)

    # TODO: Add tests when implemented


class TestPlotInstantaneousRMS(unittest.TestCase):
    """Tests for plot_instantaneous_rms function."""

    def test_not_implemented(self):
        """Test plot_instantaneous_rms raises NotImplementedError."""
        from shock_pulse_analysis.utils.plotting import plot_instantaneous_rms

        signal = np.random.randn(1000)
        irms = np.abs(signal)
        with self.assertRaises(NotImplementedError):
            plot_instantaneous_rms(signal, irms, sample_rate=102400)

    # TODO: Add tests when implemented


class TestPlotAllIntervals(unittest.TestCase):
    """Tests for plot_all_intervals function."""

    def test_not_implemented(self):
        """Test plot_all_intervals raises NotImplementedError."""
        from shock_pulse_analysis.utils.plotting import plot_all_intervals

        signal = np.random.randn(1000)
        intervals = {"t_pre": 0.1, "t_e": 0.05}
        with self.assertRaises(NotImplementedError):
            plot_all_intervals(signal, sample_rate=102400, intervals=intervals)

    # TODO: Add tests when implemented


class TestPlotValidationResults(unittest.TestCase):
    """Tests for plot_validation_results function."""

    def test_not_implemented(self):
        """Test plot_validation_results raises NotImplementedError."""
        from shock_pulse_analysis.utils.plotting import plot_validation_results

        accel = np.random.randn(1000)
        vel = np.random.randn(1000)
        disp = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            plot_validation_results(accel, vel, disp, sample_rate=102400)

    # TODO: Add tests when implemented


if __name__ == "__main__":
    unittest.main()
