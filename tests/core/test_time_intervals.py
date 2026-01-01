"""
Tests for time interval identification module.
"""

import unittest

import numpy as np


class TestShockIntervals(unittest.TestCase):
    """Tests for ShockIntervals dataclass."""

    def test_create_intervals(self):
        """Test creating ShockIntervals instance."""
        from shock_pulse_analysis.core.time_intervals import ShockIntervals

        intervals = ShockIntervals(
            t_pre=0.1,
            t_e=0.05,
            t_E=0.02,
            t_post=0.5,
            t_pre_idx=10000,
            t_e_idx=15000,
            t_E_start_idx=10500,
            t_E_end_idx=12500,
            crest_factor=5.0,
            peak_amplitude=100.0,
            peak_idx=11000,
        )

        self.assertEqual(intervals.t_pre, 0.1)
        self.assertEqual(intervals.t_e, 0.05)
        self.assertEqual(intervals.t_E, 0.02)
        self.assertEqual(intervals.t_post, 0.5)
        self.assertEqual(intervals.crest_factor, 5.0)


class TestIdentifyTPre(unittest.TestCase):
    """Tests for identify_t_pre function."""

    def test_not_implemented(self):
        """Test identify_t_pre raises NotImplementedError."""
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        signal = np.random.randn(10000)
        with self.assertRaises(NotImplementedError):
            identify_t_pre(signal, sample_rate=102400, noise_floor_level=0.01)

    # TODO: Add tests when implemented


class TestIdentifyTE(unittest.TestCase):
    """Tests for identify_t_e function."""

    def test_not_implemented(self):
        """Test identify_t_e raises NotImplementedError."""
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        signal = np.random.randn(10000)
        with self.assertRaises(NotImplementedError):
            identify_t_e(
                signal,
                sample_rate=102400,
                t_pre_idx=1000,
                noise_floor_level=0.01,
            )

    # TODO: Add tests when implemented


class TestIdentifyTEInterval(unittest.TestCase):
    """Tests for identify_t_E function."""

    def test_not_implemented(self):
        """Test identify_t_E raises NotImplementedError."""
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        signal = np.random.randn(10000)
        with self.assertRaises(NotImplementedError):
            identify_t_E(
                signal,
                sample_rate=102400,
                t_pre_idx=1000,
                t_e_idx=5000,
            )

    # TODO: Add tests when implemented


class TestIdentifyTPost(unittest.TestCase):
    """Tests for identify_t_post function."""

    def test_not_implemented(self):
        """Test identify_t_post raises NotImplementedError."""
        from shock_pulse_analysis.core.time_intervals import identify_t_post

        signal = np.random.randn(10000)
        with self.assertRaises(NotImplementedError):
            identify_t_post(
                signal,
                sample_rate=102400,
                t_e_idx=5000,
                noise_floor_level=0.01,
            )

    # TODO: Add tests when implemented


class TestComputeAllIntervals(unittest.TestCase):
    """Tests for compute_all_intervals function."""

    def test_not_implemented(self):
        """Test compute_all_intervals raises NotImplementedError."""
        from shock_pulse_analysis.core.time_intervals import compute_all_intervals

        signal = np.random.randn(10000)
        with self.assertRaises(NotImplementedError):
            compute_all_intervals(signal, sample_rate=102400)

    # TODO: Add tests when implemented


if __name__ == "__main__":
    unittest.main()
