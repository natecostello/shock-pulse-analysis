"""
Tests for noise floor detection.

Following TDD methodology - tests written before implementation.
"""

import unittest

import numpy as np

from shock_pulse_analysis.core.noise_floor import detect_noise_floor


class TestDetectNoiseFloor(unittest.TestCase):
    """Tests for detect_noise_floor function."""

    def test_returns_float(self):
        """Returns a float value."""
        # Simple signal with low-amplitude noise followed by shock
        np.random.seed(42)
        noise = np.random.randn(1000) * 0.1  # Low noise
        shock = np.concatenate([np.zeros(100), np.sin(np.linspace(0, 10, 200)) * 50])
        signal = np.concatenate([noise, shock])
        time = np.arange(len(signal)) / 10000.0

        result = detect_noise_floor(signal, time)

        self.assertIsInstance(result, float)

    def test_detects_noise_rms_in_pre_shock_region(self):
        """Correctly estimates RMS of pre-shock noise region."""
        np.random.seed(42)
        noise_amplitude = 0.5
        n_samples = 7000
        sample_rate = 10000.0

        # Continuous noise throughout entire signal (measurement system noise)
        noise = np.random.randn(n_samples) * noise_amplitude

        # Shock pulse that adds to noise (starts at sample 5000)
        shock_start = 5000
        t_shock = np.arange(n_samples - shock_start) / sample_rate
        shock = np.zeros(n_samples)
        shock[shock_start:] = (
            100.0 * np.sin(2 * np.pi * 50 * t_shock) * np.exp(-30 * t_shock)
        )

        # Signal = noise + shock (noise is always present)
        signal = noise + shock
        time = np.arange(n_samples) / sample_rate

        result = detect_noise_floor(signal, time)

        # RMS of Gaussian noise with std=sigma is approximately sigma
        # Allow 35% tolerance for statistical variation and algorithm uncertainty
        self.assertAlmostEqual(result, noise_amplitude, delta=noise_amplitude * 0.35)

    def test_ignores_shock_region(self):
        """Noise floor estimate is not affected by shock amplitude."""
        np.random.seed(42)
        noise_amplitude = 0.3
        n_samples = 6500
        sample_rate = 10000.0

        # Same continuous noise for both signals
        noise = np.random.randn(n_samples) * noise_amplitude

        # Shock pulses with different amplitudes (start at sample 5000)
        shock_start = 5000
        t_shock = np.arange(n_samples - shock_start) / sample_rate

        shock_small = np.zeros(n_samples)
        shock_small[shock_start:] = (
            10.0 * np.sin(2 * np.pi * 100 * t_shock) * np.exp(-100 * t_shock)
        )

        shock_large = np.zeros(n_samples)
        shock_large[shock_start:] = (
            100.0 * np.sin(2 * np.pi * 100 * t_shock) * np.exp(-100 * t_shock)
        )

        # Signal = noise + shock
        signal_small = noise.copy() + shock_small
        signal_large = noise.copy() + shock_large

        time = np.arange(n_samples) / sample_rate

        result_small = detect_noise_floor(signal_small, time)
        result_large = detect_noise_floor(signal_large, time)

        # Both should give approximately same noise floor (within 25%)
        self.assertAlmostEqual(
            result_small, result_large, delta=max(result_small, result_large) * 0.25
        )

    def test_positive_result(self):
        """Returns positive value (RMS is always positive)."""
        np.random.seed(42)
        signal = np.random.randn(1000) * 0.1
        time = np.arange(len(signal)) / 10000.0

        result = detect_noise_floor(signal, time)

        self.assertGreater(result, 0)

    def test_pure_noise_signal(self):
        """Handles signal that is entirely noise (no shock)."""
        np.random.seed(42)
        noise_amplitude = 1.0
        signal = np.random.randn(10000) * noise_amplitude
        time = np.arange(len(signal)) / 10000.0

        result = detect_noise_floor(signal, time)

        # Should return RMS of entire signal
        self.assertAlmostEqual(result, noise_amplitude, delta=noise_amplitude * 0.1)

    def test_validates_inputs(self):
        """Raises appropriate errors for invalid inputs."""
        valid_signal = np.array([1.0, 2.0, 3.0])
        valid_time = np.array([0.0, 0.1, 0.2])

        # Non-array inputs
        with self.assertRaises(TypeError):
            detect_noise_floor([1, 2, 3], valid_time)

        with self.assertRaises(TypeError):
            detect_noise_floor(valid_signal, [0, 1, 2])

        # Mismatched lengths
        with self.assertRaises(ValueError):
            detect_noise_floor(np.array([1, 2, 3]), np.array([0, 1]))

    def test_short_signal(self):
        """Handles short signals gracefully."""
        np.random.seed(42)
        signal = np.random.randn(100) * 0.5
        time = np.arange(len(signal)) / 10000.0

        # Should not raise, should return reasonable estimate
        result = detect_noise_floor(signal, time)

        self.assertIsInstance(result, float)
        self.assertGreater(result, 0)

    def test_dc_offset_handling(self):
        """Noise floor detection is not affected by DC offset."""
        np.random.seed(42)
        noise_amplitude = 0.5
        noise = np.random.randn(5000) * noise_amplitude

        # Signal without DC offset
        shock = np.zeros(1000)
        shock[100:200] = 50.0
        signal_no_dc = np.concatenate([noise.copy(), shock])

        # Same signal with large DC offset
        signal_with_dc = signal_no_dc + 100.0

        time = np.arange(len(signal_no_dc)) / 10000.0

        result_no_dc = detect_noise_floor(signal_no_dc, time)
        result_with_dc = detect_noise_floor(signal_with_dc, time)

        # Both should give approximately same noise floor
        self.assertAlmostEqual(
            result_no_dc, result_with_dc, delta=noise_amplitude * 0.1
        )


class TestDetectNoiseFloorMILSTD810(unittest.TestCase):
    """Tests using MIL-STD-810H example shock pulse data."""

    def test_810_case_with_noise(self):
        """Detects correct noise floor from MIL-STD-810H example with added noise."""
        import json
        import os

        import pandas as pd

        # Load test data
        test_data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        csv_path = os.path.join(test_data_dir, "810_case_with_noise.csv")
        json_path = os.path.join(test_data_dir, "810_case_ground_truth.json")

        # Skip if test data not available
        if not os.path.exists(csv_path) or not os.path.exists(json_path):
            self.skipTest("MIL-STD-810H test data not available")

        # Load signal
        df = pd.read_csv(csv_path, comment="#")
        signal = df.iloc[:, 1].values
        time = df.iloc[:, 0].values

        # Load ground truth
        with open(json_path) as f:
            gt = json.load(f)
        expected_rms = gt["noise"]["rms"]

        # Detect noise floor
        detected = detect_noise_floor(signal, time)

        # Should match within 5% (algorithm estimation error)
        self.assertAlmostEqual(
            detected,
            expected_rms,
            delta=expected_rms * 0.05,
            msg=f"Expected {expected_rms:.6f} G, got {detected:.6f} G",
        )


if __name__ == "__main__":
    unittest.main()
