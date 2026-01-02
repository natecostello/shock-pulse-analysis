"""Tests for input validation utilities."""

import unittest
import numpy as np

from shock_pulse_analysis.core.validators import (
    validate_signal_time,
    time_array_from_sample_rate,
)


class TestValidateSignalTime(unittest.TestCase):
    """Tests for validate_signal_time function."""

    def test_valid_arrays_same_length(self):
        """Accept valid signal and time arrays of same length."""
        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        time = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        # Should not raise
        validate_signal_time(signal, time)

    def test_empty_signal_raises(self):
        """Raise ValueError for empty signal array."""
        signal = np.array([])
        time = np.array([])
        with self.assertRaises(ValueError) as ctx:
            validate_signal_time(signal, time)
        self.assertIn("empty", str(ctx.exception).lower())

    def test_mismatched_lengths_raises(self):
        """Raise ValueError when signal and time have different lengths."""
        signal = np.array([1.0, 2.0, 3.0])
        time = np.array([0.0, 0.1])
        with self.assertRaises(ValueError) as ctx:
            validate_signal_time(signal, time)
        self.assertIn("length", str(ctx.exception).lower())

    def test_non_array_signal_raises(self):
        """Raise TypeError for non-array signal input."""
        signal = [1.0, 2.0, 3.0]  # list, not ndarray
        time = np.array([0.0, 0.1, 0.2])
        with self.assertRaises(TypeError) as ctx:
            validate_signal_time(signal, time)
        self.assertIn("ndarray", str(ctx.exception).lower())

    def test_non_array_time_raises(self):
        """Raise TypeError for non-array time input."""
        signal = np.array([1.0, 2.0, 3.0])
        time = [0.0, 0.1, 0.2]  # list, not ndarray
        with self.assertRaises(TypeError) as ctx:
            validate_signal_time(signal, time)
        self.assertIn("ndarray", str(ctx.exception).lower())

    def test_1d_arrays_accepted(self):
        """Accept 1D arrays."""
        signal = np.array([1.0, 2.0, 3.0])
        time = np.array([0.0, 0.1, 0.2])
        validate_signal_time(signal, time)

    def test_2d_arrays_rejected(self):
        """Reject 2D arrays."""
        signal = np.array([[1.0, 2.0], [3.0, 4.0]])
        time = np.array([[0.0, 0.1], [0.2, 0.3]])
        with self.assertRaises(ValueError) as ctx:
            validate_signal_time(signal, time)
        self.assertIn("1d", str(ctx.exception).lower())

    def test_single_element_arrays_accepted(self):
        """Accept single-element arrays (edge case)."""
        signal = np.array([1.0])
        time = np.array([0.0])
        validate_signal_time(signal, time)


class TestTimeArrayFromSampleRate(unittest.TestCase):
    """Tests for time_array_from_sample_rate function."""

    def test_generates_correct_length(self):
        """Generate time array with correct number of samples."""
        n_samples = 100
        sample_rate = 1000.0
        time = time_array_from_sample_rate(n_samples, sample_rate)
        self.assertEqual(len(time), n_samples)

    def test_starts_at_zero(self):
        """Time array starts at 0."""
        time = time_array_from_sample_rate(100, 1000.0)
        self.assertEqual(time[0], 0.0)

    def test_correct_spacing(self):
        """Time array has correct sample spacing (1/sample_rate)."""
        sample_rate = 1000.0
        time = time_array_from_sample_rate(100, sample_rate)
        dt = time[1] - time[0]
        self.assertAlmostEqual(dt, 1.0 / sample_rate)

    def test_correct_duration(self):
        """Time array has correct total duration."""
        n_samples = 1000
        sample_rate = 10000.0
        time = time_array_from_sample_rate(n_samples, sample_rate)
        expected_duration = (n_samples - 1) / sample_rate
        self.assertAlmostEqual(time[-1], expected_duration)

    def test_returns_ndarray(self):
        """Returns numpy ndarray."""
        time = time_array_from_sample_rate(100, 1000.0)
        self.assertIsInstance(time, np.ndarray)

    def test_zero_samples_raises(self):
        """Raise ValueError for zero samples."""
        with self.assertRaises(ValueError):
            time_array_from_sample_rate(0, 1000.0)

    def test_negative_samples_raises(self):
        """Raise ValueError for negative samples."""
        with self.assertRaises(ValueError):
            time_array_from_sample_rate(-10, 1000.0)

    def test_zero_sample_rate_raises(self):
        """Raise ValueError for zero sample rate."""
        with self.assertRaises(ValueError):
            time_array_from_sample_rate(100, 0.0)

    def test_negative_sample_rate_raises(self):
        """Raise ValueError for negative sample rate."""
        with self.assertRaises(ValueError):
            time_array_from_sample_rate(100, -1000.0)


if __name__ == "__main__":
    unittest.main()
