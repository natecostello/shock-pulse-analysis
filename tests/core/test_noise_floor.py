"""
Tests for noise floor detection module.
"""

import unittest

import numpy as np


class TestDetectNoiseFloor(unittest.TestCase):
    """Tests for detect_noise_floor function."""

    def test_not_implemented(self):
        """Test detect_noise_floor raises NotImplementedError."""
        from shock_pulse_analysis.core.noise_floor import detect_noise_floor

        signal = np.random.randn(1000) * 0.01  # Low-level noise
        with self.assertRaises(NotImplementedError):
            detect_noise_floor(signal, sample_rate=102400)

    # TODO: Add tests when implemented
    # def test_rms_method(self):
    #     """Test noise floor detection with RMS method."""
    #     pass
    #
    # def test_std_method(self):
    #     """Test noise floor detection with STD method."""
    #     pass
    #
    # def test_empty_signal_raises(self):
    #     """Test that empty signal raises ValueError."""
    #     pass


class TestComputeSNR(unittest.TestCase):
    """Tests for compute_snr function."""

    def test_not_implemented(self):
        """Test compute_snr raises NotImplementedError."""
        from shock_pulse_analysis.core.noise_floor import compute_snr

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            compute_snr(signal, noise_floor_level=0.01)

    # TODO: Add tests when implemented
    # def test_snr_calculation(self):
    #     """Test SNR calculation is correct."""
    #     pass
    #
    # def test_zero_noise_raises(self):
    #     """Test that zero noise floor raises ValueError."""
    #     pass


class TestValidateNoiseFloor(unittest.TestCase):
    """Tests for validate_noise_floor function."""

    def test_not_implemented(self):
        """Test validate_noise_floor raises NotImplementedError."""
        from shock_pulse_analysis.core.noise_floor import validate_noise_floor

        pre_signal = np.random.randn(1000) * 0.01
        post_signal = np.random.randn(1000) * 0.02
        with self.assertRaises(NotImplementedError):
            validate_noise_floor(pre_signal, post_signal, sample_rate=102400)

    # TODO: Add tests when implemented


if __name__ == "__main__":
    unittest.main()
