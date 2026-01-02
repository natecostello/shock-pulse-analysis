"""Tests for crest_factor module."""

import unittest
import numpy as np

from shock_pulse_analysis.core.crest_factor import compute_crest_factor


class TestComputeCrestFactor(unittest.TestCase):
    """Tests for compute_crest_factor function."""

    def test_returns_float(self):
        """compute_crest_factor should return a float."""
        time = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 10 * time)
        result = compute_crest_factor(signal, time)
        self.assertIsInstance(result, float)

    def test_pure_sine_wave_crest_factor(self):
        """Pure sine wave has crest factor of sqrt(2) ≈ 1.414."""
        time = np.linspace(0, 1, 10000)
        signal = np.sin(2 * np.pi * 10 * time)
        cf = compute_crest_factor(signal, time)
        # Sine wave: peak = 1, RMS = 1/sqrt(2) => CF = sqrt(2)
        self.assertAlmostEqual(cf, np.sqrt(2), places=1)

    def test_square_wave_crest_factor(self):
        """Square wave has crest factor of 1 (peak = RMS)."""
        time = np.linspace(0, 1, 10000)
        signal = np.sign(np.sin(2 * np.pi * 10 * time))
        cf = compute_crest_factor(signal, time)
        # Square wave: peak = 1, RMS = 1 => CF = 1
        self.assertAlmostEqual(cf, 1.0, places=1)

    def test_impulsive_signal_high_crest_factor(self):
        """Impulsive signal should have high crest factor."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        # Single spike at center
        signal[5000] = 10.0
        cf = compute_crest_factor(signal, time)
        # High peak, low RMS => high CF
        self.assertGreater(cf, 5.0)

    def test_t_e_limits_analysis_region(self):
        """When t_e is provided, only that region should be analyzed."""
        time = np.linspace(0, 2, 20000)
        # First half: low amplitude sine, Second half: high amplitude sine
        signal = np.where(
            time < 1.0, np.sin(2 * np.pi * 10 * time), 5 * np.sin(2 * np.pi * 10 * time)
        )

        # Analyze only first half (low amplitude)
        cf_first = compute_crest_factor(signal, time, t_e=(0.0, 1.0))
        # Analyze only second half (high amplitude)
        cf_second = compute_crest_factor(signal, time, t_e=(1.0, 2.0))

        # Both halves are sine waves, so CF should be similar (~sqrt(2))
        self.assertAlmostEqual(cf_first, np.sqrt(2), places=1)
        self.assertAlmostEqual(cf_second, np.sqrt(2), places=1)

    def test_t_e_none_uses_full_signal(self):
        """When t_e=None, full signal should be used."""
        time = np.linspace(0, 1, 10000)
        signal = np.sin(2 * np.pi * 10 * time)

        cf_full = compute_crest_factor(signal, time, t_e=None)
        cf_explicit = compute_crest_factor(signal, time, t_e=(0.0, 1.0))

        self.assertAlmostEqual(cf_full, cf_explicit, places=2)

    def test_n_intervals_parameter(self):
        """n_intervals parameter should control number of analysis windows."""
        time = np.linspace(0, 1, 10000)
        signal = np.sin(2 * np.pi * 10 * time)

        # Different n_intervals should give similar results for uniform signal
        cf_10 = compute_crest_factor(signal, time, n_intervals=10)
        cf_20 = compute_crest_factor(signal, time, n_intervals=20)

        # For a uniform sine wave, results should be close
        self.assertAlmostEqual(cf_10, cf_20, places=1)

    def test_validates_signal_time_length(self):
        """Should raise ValueError if signal and time have different lengths."""
        time = np.linspace(0, 1, 100)
        signal = np.zeros(50)  # Different length

        with self.assertRaises(ValueError):
            compute_crest_factor(signal, time)

    def test_empty_signal_raises(self):
        """Should raise ValueError for empty signal."""
        time = np.array([])
        signal = np.array([])

        with self.assertRaises(ValueError):
            compute_crest_factor(signal, time)

    def test_invalid_t_e_raises(self):
        """Should raise ValueError for invalid t_e interval."""
        time = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 10 * time)

        # t_e end before start
        with self.assertRaises(ValueError):
            compute_crest_factor(signal, time, t_e=(0.5, 0.2))

    def test_milstd_810h_example(self):
        """Test against MIL-STD-810H example values (CF ≈ 5)."""
        import json
        import os

        # Load test data
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        csv_path = os.path.join(data_dir, "810_case_time_series.csv")
        json_path = os.path.join(data_dir, "810_case_ground_truth.json")

        if not os.path.exists(csv_path):
            self.skipTest("Test data not available")

        # Load signal
        import pandas as pd

        df = pd.read_csv(csv_path, comment="#", names=["time", "accel"])
        time = df["time"].values
        signal = df["accel"].values

        # Load ground truth
        with open(json_path) as f:
            ground_truth = json.load(f)

        expected_cf = ground_truth["crest_factor"]
        t_e = (
            ground_truth["intervals"]["t_e"]["start_s"],
            ground_truth["intervals"]["t_e"]["end_s"],
        )

        # Compute CF
        cf = compute_crest_factor(signal, time, t_e=t_e)

        # MIL-STD-810H example has CF ≈ 5, allow 20% tolerance
        self.assertAlmostEqual(cf, expected_cf, delta=expected_cf * 0.2)


if __name__ == "__main__":
    unittest.main()
