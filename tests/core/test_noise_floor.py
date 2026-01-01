"""
Tests for noise floor detection module.
"""

import unittest

import numpy as np


class TestDetectNoiseFloor(unittest.TestCase):
    """Tests for detect_noise_floor function."""

    def test_detect_noise_floor_rms_with_known_gaussian_noise(self):
        """Test noise floor detection with known Gaussian noise using RMS method."""
        from shock_pulse_analysis.core.noise_floor import detect_noise_floor

        # Create Gaussian noise with known standard deviation
        np.random.seed(42)  # For reproducibility
        known_std = 0.1
        signal = np.random.randn(10000) * known_std

        noise_level, stats = detect_noise_floor(signal, sample_rate=102400, method="rms")

        # For Gaussian noise, RMS ≈ std (when mean=0)
        self.assertAlmostEqual(noise_level, known_std, delta=0.01)
        self.assertIn("mean", stats)
        self.assertIn("std", stats)
        self.assertIn("rms", stats)

    def test_detect_noise_floor_std_method(self):
        """Test noise floor detection with STD method."""
        from shock_pulse_analysis.core.noise_floor import detect_noise_floor

        np.random.seed(42)
        known_std = 0.05
        signal = np.random.randn(10000) * known_std

        noise_level, stats = detect_noise_floor(signal, sample_rate=102400, method="std")

        self.assertAlmostEqual(noise_level, known_std, delta=0.005)

    def test_detect_noise_floor_with_dc_offset(self):
        """Test that DC offset doesn't affect noise floor detection."""
        from shock_pulse_analysis.core.noise_floor import detect_noise_floor

        np.random.seed(42)
        known_std = 0.1
        dc_offset = 5.0
        signal = np.random.randn(10000) * known_std + dc_offset

        noise_level, stats = detect_noise_floor(signal, sample_rate=102400, method="std")

        # STD should be unaffected by DC offset
        self.assertAlmostEqual(noise_level, known_std, delta=0.01)

    def test_detect_noise_floor_empty_signal_raises(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.core.noise_floor import detect_noise_floor

        with self.assertRaises(ValueError):
            detect_noise_floor(np.array([]), sample_rate=102400)

    def test_detect_noise_floor_invalid_method_raises(self):
        """Test that invalid method raises ValueError."""
        from shock_pulse_analysis.core.noise_floor import detect_noise_floor

        signal = np.random.randn(1000)
        with self.assertRaises(ValueError):
            detect_noise_floor(signal, sample_rate=102400, method="invalid")


class TestComputeSNR(unittest.TestCase):
    """Tests for compute_snr function."""

    def test_compute_snr_with_known_values(self):
        """Test SNR calculation with known full scale and noise floor."""
        from shock_pulse_analysis.core.noise_floor import compute_snr

        # Signal with peak of 100, noise floor of 0.1
        # SNR = 20 * log10(100 / 0.1) = 20 * log10(1000) = 60 dB
        np.random.seed(42)
        noise = np.random.randn(10000) * 0.1
        signal = noise.copy()
        signal[5000] = 100.0  # Add peak

        snr = compute_snr(signal, noise_floor_level=0.1)
        self.assertAlmostEqual(snr, 60.0, delta=0.1)

    def test_compute_snr_with_explicit_full_scale(self):
        """Test SNR with explicitly provided full scale value."""
        from shock_pulse_analysis.core.noise_floor import compute_snr

        signal = np.random.randn(1000) * 0.1
        # Full scale = 10, noise = 0.1
        # SNR = 20 * log10(10 / 0.1) = 40 dB
        snr = compute_snr(signal, noise_floor_level=0.1, full_scale=10.0)
        self.assertAlmostEqual(snr, 40.0, delta=0.1)

    def test_compute_snr_zero_noise_raises(self):
        """Test that zero noise floor raises ValueError."""
        from shock_pulse_analysis.core.noise_floor import compute_snr

        signal = np.random.randn(1000)
        with self.assertRaises(ValueError):
            compute_snr(signal, noise_floor_level=0.0)

    def test_compute_snr_negative_noise_raises(self):
        """Test that negative noise floor raises ValueError."""
        from shock_pulse_analysis.core.noise_floor import compute_snr

        signal = np.random.randn(1000)
        with self.assertRaises(ValueError):
            compute_snr(signal, noise_floor_level=-0.1)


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
