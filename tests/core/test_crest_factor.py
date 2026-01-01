"""
Tests for crest factor computation module.
"""

import unittest

import numpy as np


class TestComputeCrestFactor(unittest.TestCase):
    """Tests for compute_crest_factor function."""

    def test_sine_wave_crest_factor(self):
        """Test crest factor of sine wave (should be sqrt(2) ≈ 1.414)."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        # Pure sine wave: peak = 1, RMS = 1/sqrt(2), CF = sqrt(2)
        t = np.linspace(0, 2 * np.pi, 10000, endpoint=False)
        signal = np.sin(t)

        cf = compute_crest_factor(signal)

        self.assertAlmostEqual(cf, np.sqrt(2), delta=0.01)

    def test_square_wave_crest_factor(self):
        """Test crest factor of square wave (should be 1.0)."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        # Square wave: peak = 1, RMS = 1, CF = 1
        signal = np.ones(1000)
        signal[::2] = -1  # Alternating +1, -1

        cf = compute_crest_factor(signal)

        self.assertAlmostEqual(cf, 1.0, delta=0.01)

    def test_windowed_crest_factor(self):
        """Test windowed crest factor returns array."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        signal = np.random.randn(10000)
        window_size = 1000

        cf_array = compute_crest_factor(signal, window_size=window_size)

        # Should return array with 10 values (10000 / 1000)
        self.assertEqual(len(cf_array), 10)
        self.assertTrue(np.all(cf_array > 0))

    def test_empty_signal_raises(self):
        """Test empty signal raises ValueError."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        with self.assertRaises(ValueError):
            compute_crest_factor(np.array([]))

    def test_zero_rms_raises(self):
        """Test signal with zero RMS raises ValueError."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        # All zeros has RMS = 0
        with self.assertRaises(ValueError):
            compute_crest_factor(np.zeros(100))

    def test_window_too_large_raises(self):
        """Test window larger than signal raises ValueError."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        signal = np.random.randn(100)
        with self.assertRaises(ValueError):
            compute_crest_factor(signal, window_size=200)

    def test_windowed_zero_rms_window(self):
        """Test windowed CF handles zero-RMS windows."""
        from shock_pulse_analysis.core.crest_factor import compute_crest_factor

        # Signal with one all-zero window
        signal = np.random.randn(1000)
        signal[500:600] = 0.0  # Make one window all zeros

        # Should not raise, but return 0 for that window
        cf_array = compute_crest_factor(signal, window_size=100)
        self.assertEqual(len(cf_array), 10)


class TestComputeMaximumCrestFactor(unittest.TestCase):
    """Tests for compute_maximum_crest_factor function."""

    def test_signal_too_short_raises(self):
        """Test signal too short for intervals raises ValueError."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_maximum_crest_factor,
        )

        # Signal with 5 samples, asking for 10 intervals
        signal = np.random.randn(5)
        with self.assertRaises(ValueError):
            compute_maximum_crest_factor(
                signal, sample_rate=1000, t_e_duration=0.005, num_intervals=10
            )

    def test_max_cf_returns_tuple(self):
        """Test function returns (max_cf, cf_array) tuple."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_maximum_crest_factor,
        )

        # Create signal with known duration
        sample_rate = 10000.0
        t_e_duration = 0.1  # 100ms = 1000 samples
        signal = np.random.randn(1000)

        max_cf, cf_array = compute_maximum_crest_factor(
            signal, sample_rate, t_e_duration, num_intervals=10
        )

        self.assertIsInstance(max_cf, float)
        self.assertEqual(len(cf_array), 10)

    def test_max_cf_is_maximum_of_array(self):
        """Test max_cf equals max of cf_array."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_maximum_crest_factor,
        )

        np.random.seed(42)
        sample_rate = 10000.0
        t_e_duration = 0.1
        signal = np.random.randn(1000)

        max_cf, cf_array = compute_maximum_crest_factor(
            signal, sample_rate, t_e_duration, num_intervals=10
        )

        self.assertAlmostEqual(max_cf, np.max(cf_array), places=10)

    def test_max_cf_default_10_intervals(self):
        """Test default num_intervals is 10 per MIL-STD."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_maximum_crest_factor,
        )

        sample_rate = 10000.0
        t_e_duration = 0.1
        signal = np.random.randn(1000)

        max_cf, cf_array = compute_maximum_crest_factor(
            signal, sample_rate, t_e_duration
        )

        self.assertEqual(len(cf_array), 10)


class TestComputeEnergyThreshold(unittest.TestCase):
    """Tests for compute_energy_threshold function."""

    def test_threshold_calculation(self):
        """Test threshold equals peak/cf."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_energy_threshold,
        )

        # From MIL-STD example: A_pk = 98.17 G, CF = 5 -> ~19.63 G
        threshold = compute_energy_threshold(
            peak_amplitude=98.17, crest_factor=5.0
        )

        self.assertAlmostEqual(threshold, 19.634, places=2)

    def test_default_crest_factor_3(self):
        """Test default CF = 3 (historical one-third peak criterion)."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_energy_threshold,
        )

        threshold = compute_energy_threshold(peak_amplitude=100.0)

        # 100 / 3 = 33.33...
        self.assertAlmostEqual(threshold, 100.0 / 3.0, places=5)

    def test_invalid_peak_raises(self):
        """Test non-positive peak raises ValueError."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_energy_threshold,
        )

        with self.assertRaises(ValueError):
            compute_energy_threshold(peak_amplitude=0.0)

        with self.assertRaises(ValueError):
            compute_energy_threshold(peak_amplitude=-10.0)

    def test_invalid_cf_raises(self):
        """Test non-positive CF raises ValueError."""
        from shock_pulse_analysis.core.crest_factor import (
            compute_energy_threshold,
        )

        with self.assertRaises(ValueError):
            compute_energy_threshold(peak_amplitude=100.0, crest_factor=0.0)

        with self.assertRaises(ValueError):
            compute_energy_threshold(peak_amplitude=100.0, crest_factor=-1.0)


if __name__ == "__main__":
    unittest.main()
