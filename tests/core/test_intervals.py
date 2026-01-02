"""Tests for intervals module."""

import json
import os
import unittest

import numpy as np
import pandas as pd

from shock_pulse_analysis.core.intervals import (
    analyze_shock,
    find_t_e,
    find_t_E,
    find_t_post,
    find_t_pre,
)


class TestFindTe(unittest.TestCase):
    """Tests for find_t_e function."""

    def test_returns_tuple(self):
        """find_t_e should return a tuple of two floats."""
        # Simple shock: noise, then pulse, then decay
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        # Add shock pulse at t=0.2 to t=0.5
        shock_mask = (time >= 0.2) & (time <= 0.5)
        signal[shock_mask] = 10 * np.sin(2 * np.pi * 20 * time[shock_mask])
        # Add small noise everywhere
        signal += np.random.randn(len(signal)) * 0.01

        irms = np.abs(signal)
        noise_rms = 0.01

        result = find_t_e(signal, time, irms, noise_rms)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], float)
        self.assertIsInstance(result[1], float)

    def test_start_before_end(self):
        """T_e start should be before end."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0.2) & (time <= 0.5)
        signal[shock_mask] = 10 * np.sin(2 * np.pi * 20 * time[shock_mask])
        signal += np.random.randn(len(signal)) * 0.01

        irms = np.abs(signal)
        noise_rms = 0.01

        t_e_start, t_e_end = find_t_e(signal, time, irms, noise_rms)

        self.assertLess(t_e_start, t_e_end)

    def test_captures_shock_region(self):
        """T_e should capture the main shock region."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        # Shock from t=0.2 to t=0.6
        shock_mask = (time >= 0.2) & (time <= 0.6)
        signal[shock_mask] = 10 * np.exp(-5 * (time[shock_mask] - 0.2))
        signal += np.random.randn(len(signal)) * 0.01

        irms = np.abs(signal)
        noise_rms = 0.01

        t_e_start, t_e_end = find_t_e(signal, time, irms, noise_rms)

        # T_e should start near 0.2 and end somewhere after the main pulse
        self.assertLess(t_e_start, 0.25)
        self.assertGreater(t_e_end, 0.3)

    def test_validates_inputs(self):
        """Should raise ValueError for invalid inputs."""
        time = np.linspace(0, 1, 100)
        signal = np.zeros(50)  # Wrong length
        irms = np.abs(signal)

        with self.assertRaises(ValueError):
            find_t_e(signal, time, irms, 0.01)

    def test_milstd_810h_example(self):
        """Test against MIL-STD-810H example data."""
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        csv_path = os.path.join(data_dir, "810_case_with_noise.csv")
        json_path = os.path.join(data_dir, "810_case_ground_truth.json")

        if not os.path.exists(csv_path):
            self.skipTest("Test data not available")

        df = pd.read_csv(csv_path, comment="#", names=["time", "accel"])
        time = df["time"].values
        signal = df["accel"].values

        with open(json_path) as f:
            ground_truth = json.load(f)

        # Compute IRMS and noise
        irms = np.abs(signal)
        noise_rms = ground_truth["noise"]["rms"]
        expected_start = ground_truth["intervals"]["t_e"]["start_s"]
        expected_end = ground_truth["intervals"]["t_e"]["end_s"]

        t_e_start, t_e_end = find_t_e(signal, time, irms, noise_rms)

        # Allow 20% tolerance on duration
        expected_duration = expected_end - expected_start
        actual_duration = t_e_end - t_e_start
        self.assertAlmostEqual(
            actual_duration, expected_duration, delta=expected_duration * 0.20
        )


class TestFindTE(unittest.TestCase):
    """Tests for find_t_E function."""

    def test_returns_tuple(self):
        """find_t_E should return a tuple of two floats."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0.2) & (time <= 0.5)
        signal[shock_mask] = 10 * np.sin(2 * np.pi * 20 * time[shock_mask])

        t_e = (0.2, 0.6)
        crest_factor = 3.0

        result = find_t_E(signal, time, t_e, crest_factor)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_t_E_within_t_e(self):
        """T_E should be contained within T_e."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0.2) & (time <= 0.5)
        signal[shock_mask] = 10 * np.sin(2 * np.pi * 20 * time[shock_mask])

        t_e = (0.15, 0.6)
        crest_factor = 3.0

        t_E_start, t_E_end = find_t_E(signal, time, t_e, crest_factor)

        self.assertGreaterEqual(t_E_start, t_e[0])
        self.assertLessEqual(t_E_end, t_e[1])

    def test_higher_cf_gives_longer_t_E(self):
        """Higher crest factor should give longer T_E (more points above threshold)."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0.2) & (time <= 0.5)
        signal[shock_mask] = 10 * np.sin(2 * np.pi * 20 * time[shock_mask])

        t_e = (0.15, 0.6)

        # Lower CF = higher threshold = shorter T_E
        _, t_E_end_low = find_t_E(signal, time, t_e, crest_factor=2.0)
        t_E_start_low, _ = find_t_E(signal, time, t_e, crest_factor=2.0)

        # Higher CF = lower threshold = longer T_E
        t_E_start_high, t_E_end_high = find_t_E(signal, time, t_e, crest_factor=5.0)

        duration_low = t_E_end_low - t_E_start_low
        duration_high = t_E_end_high - t_E_start_high

        self.assertGreater(duration_high, duration_low)

    def test_milstd_810h_example(self):
        """Test against MIL-STD-810H example data."""
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        csv_path = os.path.join(data_dir, "810_case_with_noise.csv")
        json_path = os.path.join(data_dir, "810_case_ground_truth.json")

        if not os.path.exists(csv_path):
            self.skipTest("Test data not available")

        df = pd.read_csv(csv_path, comment="#", names=["time", "accel"])
        time = df["time"].values
        signal = df["accel"].values

        with open(json_path) as f:
            ground_truth = json.load(f)

        t_e = (
            ground_truth["intervals"]["t_e"]["start_s"],
            ground_truth["intervals"]["t_e"]["end_s"],
        )
        crest_factor = ground_truth["crest_factor"]
        expected_duration = ground_truth["intervals"]["t_E"]["duration_s"]

        t_E_start, t_E_end = find_t_E(signal, time, t_e, crest_factor)
        actual_duration = t_E_end - t_E_start

        # Allow 20% tolerance
        self.assertAlmostEqual(
            actual_duration, expected_duration, delta=expected_duration * 0.2
        )


class TestFindTPre(unittest.TestCase):
    """Tests for find_t_pre function."""

    def test_returns_tuple(self):
        """find_t_pre should return a tuple of two floats."""
        time = np.linspace(-0.1, 1, 11000)
        signal = np.zeros_like(time)
        # Shock starts at t=0
        shock_mask = time >= 0
        signal[shock_mask] = 10 * np.exp(-5 * time[shock_mask])
        signal += np.random.randn(len(signal)) * 0.01

        noise_rms = 0.01

        result = find_t_pre(signal, time, noise_rms)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_ends_before_shock(self):
        """T_pre should end before the shock begins."""
        time = np.linspace(-0.1, 1, 11000)
        signal = np.zeros_like(time)
        # Shock starts at t=0
        shock_mask = time >= 0
        signal[shock_mask] = 10 * np.exp(-5 * time[shock_mask])
        signal += np.random.randn(len(signal)) * 0.01

        noise_rms = 0.01

        t_pre_start, t_pre_end = find_t_pre(signal, time, noise_rms)

        # T_pre should end near t=0 (shock onset)
        self.assertLess(t_pre_end, 0.05)

    def test_starts_at_signal_beginning(self):
        """T_pre typically starts at the beginning of the signal."""
        time = np.linspace(-0.1, 1, 11000)
        signal = np.zeros_like(time)
        shock_mask = time >= 0
        signal[shock_mask] = 10 * np.exp(-5 * time[shock_mask])
        signal += np.random.randn(len(signal)) * 0.01

        noise_rms = 0.01

        t_pre_start, _ = find_t_pre(signal, time, noise_rms)

        self.assertAlmostEqual(t_pre_start, time[0], places=2)


class TestFindTPost(unittest.TestCase):
    """Tests for find_t_post function."""

    def test_returns_tuple(self):
        """find_t_post should return a tuple of two floats."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0.1) & (time <= 0.3)
        signal[shock_mask] = 10 * np.exp(-10 * (time[shock_mask] - 0.1))
        signal += np.random.randn(len(signal)) * 0.01

        t_e = (0.1, 0.4)
        noise_rms = 0.01

        result = find_t_post(signal, time, t_e, noise_rms)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_starts_at_t_e_end(self):
        """T_post should start at the end of T_e."""
        time = np.linspace(0, 1, 10000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0.1) & (time <= 0.3)
        signal[shock_mask] = 10 * np.exp(-10 * (time[shock_mask] - 0.1))
        signal += np.random.randn(len(signal)) * 0.01

        t_e = (0.1, 0.4)
        noise_rms = 0.01

        t_post_start, _ = find_t_post(signal, time, t_e, noise_rms)

        self.assertAlmostEqual(t_post_start, t_e[1], places=2)


class TestAnalyzeShock(unittest.TestCase):
    """Tests for analyze_shock function."""

    def test_returns_dict(self):
        """analyze_shock should return a dictionary."""
        time = np.linspace(-0.1, 1, 11000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0) & (time <= 0.3)
        signal[shock_mask] = 10 * np.exp(-5 * time[shock_mask])
        signal += np.random.randn(len(signal)) * 0.01

        result = analyze_shock(signal, time)

        self.assertIsInstance(result, dict)

    def test_contains_required_keys(self):
        """Result should contain all required keys."""
        time = np.linspace(-0.1, 1, 11000)
        signal = np.zeros_like(time)
        shock_mask = (time >= 0) & (time <= 0.3)
        signal[shock_mask] = 10 * np.exp(-5 * time[shock_mask])
        signal += np.random.randn(len(signal)) * 0.01

        result = analyze_shock(signal, time)

        required_keys = [
            "noise_floor_rms",
            "t_pre",
            "t_e",
            "t_E",
            "t_post",
            "crest_factor",
            "peak_amplitude",
            "peak_time",
        ]
        for key in required_keys:
            self.assertIn(key, result)

    def test_milstd_810h_example(self):
        """Test against MIL-STD-810H example data."""
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        csv_path = os.path.join(data_dir, "810_case_with_noise.csv")
        json_path = os.path.join(data_dir, "810_case_ground_truth.json")

        if not os.path.exists(csv_path):
            self.skipTest("Test data not available")

        df = pd.read_csv(csv_path, comment="#", names=["time", "accel"])
        time = df["time"].values
        signal = df["accel"].values

        with open(json_path) as f:
            ground_truth = json.load(f)

        result = analyze_shock(signal, time)

        # Check peak amplitude
        expected_peak = ground_truth["peak"]["amplitude_g"]
        self.assertAlmostEqual(
            result["peak_amplitude"], expected_peak, delta=expected_peak * 0.05
        )

        # Check crest factor (20% tolerance)
        expected_cf = ground_truth["crest_factor"]
        self.assertAlmostEqual(
            result["crest_factor"], expected_cf, delta=expected_cf * 0.2
        )


if __name__ == "__main__":
    unittest.main()
