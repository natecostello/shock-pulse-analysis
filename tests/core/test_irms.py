"""Tests for irms module."""

import unittest

import numpy as np

from shock_pulse_analysis.core.irms import compute_irms


class TestComputeIrms(unittest.TestCase):
    """Tests for compute_irms function."""

    def test_returns_ndarray(self):
        """Returns numpy ndarray."""
        signal = np.array([1.0, -2.0, 3.0, -4.0])
        time = np.array([0.0, 0.1, 0.2, 0.3])

        result = compute_irms(signal, time)

        self.assertIsInstance(result, np.ndarray)

    def test_same_length_as_input(self):
        """Output has same length as input signal."""
        signal = np.random.randn(1000)
        time = np.arange(1000) / 10000.0

        result = compute_irms(signal, time)

        self.assertEqual(len(result), len(signal))

    def test_returns_absolute_values(self):
        """IRMS is absolute value of detrended signal."""
        # Signal with zero mean (no DC offset)
        signal = np.array([1.0, -2.0, 3.0, -4.0, 2.0])
        time = np.arange(5) / 10.0

        result = compute_irms(signal, time)

        # All values should be non-negative
        self.assertTrue(np.all(result >= 0))

    def test_removes_dc_offset(self):
        """DC offset is removed before computing IRMS."""
        # Signal with large DC offset
        dc_offset = 100.0
        ac_signal = np.array([1.0, -1.0, 1.0, -1.0])
        signal = ac_signal + dc_offset
        time = np.arange(4) / 10.0

        result = compute_irms(signal, time)

        # IRMS should reflect AC component, not DC
        # After DC removal, signal is approximately ac_signal
        # IRMS = |ac_signal| ≈ [1, 1, 1, 1]
        expected_max = 2.0  # Allow some tolerance
        self.assertTrue(np.all(result < expected_max))

    def test_pure_sine_wave(self):
        """IRMS of sine wave equals absolute value."""
        t = np.linspace(0, 2 * np.pi, 1000)
        signal = np.sin(t)
        time = t

        result = compute_irms(signal, time)

        # IRMS should equal |sin(t)|
        expected = np.abs(signal)
        np.testing.assert_array_almost_equal(result, expected, decimal=5)

    def test_peak_preserved(self):
        """Peak amplitude is preserved in IRMS."""
        # Shock-like signal
        signal = np.zeros(1000)
        signal[500] = 100.0  # Peak
        signal[501] = -50.0
        time = np.arange(1000) / 10000.0

        result = compute_irms(signal, time)

        # Peak should be very close to original (small DC offset effect)
        self.assertAlmostEqual(np.max(result), 100.0, delta=1.0)

    def test_validates_inputs(self):
        """Raises appropriate errors for invalid inputs."""
        valid_signal = np.array([1.0, 2.0, 3.0])
        valid_time = np.array([0.0, 0.1, 0.2])

        # Non-array inputs
        with self.assertRaises(TypeError):
            compute_irms([1, 2, 3], valid_time)

        with self.assertRaises(TypeError):
            compute_irms(valid_signal, [0, 1, 2])

        # Mismatched lengths
        with self.assertRaises(ValueError):
            compute_irms(np.array([1, 2, 3]), np.array([0, 1]))

    def test_empty_signal_raises(self):
        """Raises ValueError for empty signal."""
        with self.assertRaises(ValueError):
            compute_irms(np.array([]), np.array([]))


if __name__ == "__main__":
    unittest.main()
