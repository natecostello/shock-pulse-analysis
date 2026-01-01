"""
Tests for crest factor computation module.
"""

import unittest

import numpy as np


class TestComputeCrestFactor(unittest.TestCase):
    """Tests for compute_crest_factor function."""

    def test_not_implemented(self):
        """Test compute_crest_factor raises NotImplementedError."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            compute_crest_factor(signal)

    # TODO: Add tests when implemented
    # def test_sine_wave_crest_factor(self):
    #     """Test crest factor of sine wave (should be sqrt(2))."""
    #     pass
    #
    # def test_windowed_crest_factor(self):
    #     """Test windowed crest factor computation."""
    #     pass


class TestComputeMaximumCrestFactor(unittest.TestCase):
    """Tests for compute_maximum_crest_factor function."""

    def test_not_implemented(self):
        """Test compute_maximum_crest_factor raises NotImplementedError."""
        from shock_pulse_analysis.core.crest_factor import compute_maximum_crest_factor

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            compute_maximum_crest_factor(
                signal,
                sample_rate=102400,
                t_e_duration=0.01,
            )

    # TODO: Add tests when implemented


class TestComputeEnergyThreshold(unittest.TestCase):
    """Tests for compute_energy_threshold function."""

    def test_not_implemented(self):
        """Test compute_energy_threshold raises NotImplementedError."""
        from shock_pulse_analysis.core.crest_factor import compute_energy_threshold

        with self.assertRaises(NotImplementedError):
            compute_energy_threshold(peak_amplitude=100.0, crest_factor=5.0)

    # TODO: Add tests when implemented
    # def test_threshold_calculation(self):
    #     """Test threshold equals peak/cf."""
    #     pass
    #
    # def test_invalid_peak_raises(self):
    #     """Test that non-positive peak raises ValueError."""
    #     pass


if __name__ == "__main__":
    unittest.main()
