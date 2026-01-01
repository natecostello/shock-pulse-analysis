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

    def test_clear_shock_onset(self):
        """Test T_pre detection with clear shock onset.

        Signal: 0.1s of noise followed by shock.
        Expected: T_pre should be approximately 0.1s.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        sample_rate = 10000  # 10 kHz
        noise_std = 0.01  # Noise floor level

        # Create signal: 0.1s noise + shock
        t_pre_samples = int(0.1 * sample_rate)  # 1000 samples
        noise = np.random.randn(t_pre_samples) * noise_std

        # Shock: starts with zero crossing then large amplitude
        shock = np.concatenate([
            np.array([0.0]),  # zero crossing
            np.linspace(0, 50, 500),  # ramp up
            np.linspace(50, -30, 300),  # shock oscillation
            np.linspace(-30, 0, 200),
        ])

        signal = np.concatenate([noise, shock])

        t_pre, idx = identify_t_pre(signal, sample_rate, noise_std)

        # T_pre should be close to 0.1s (1000 samples / 10000 Hz)
        self.assertAlmostEqual(t_pre, 0.1, delta=0.01)
        # Index should be close to 1000
        self.assertAlmostEqual(idx, t_pre_samples, delta=50)

    def test_detects_zero_crossing_at_onset(self):
        """Test that T_pre ends at zero crossing before shock onset.

        Per MIL-STD: Start is "zero crossing for the first measurement
        acceleration above the instrumentation noise floor."
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        sample_rate = 10000
        noise_std = 0.01

        # Build signal with known zero crossing
        # Noise region (small values)
        noise = np.random.randn(1000) * noise_std
        # Ensure signal crosses zero then goes large
        transition = np.array([-0.005, 0.0, 0.5, 2.0, 5.0])
        shock = np.sin(np.linspace(0, 10 * np.pi, 500)) * 50

        signal = np.concatenate([noise, transition, shock])

        t_pre, idx = identify_t_pre(signal, sample_rate, noise_std)

        # Index should be at or near the zero crossing (index ~1001)
        self.assertGreaterEqual(idx, 1000)
        self.assertLessEqual(idx, 1005)

    def test_threshold_multiplier_sensitivity(self):
        """Test that threshold_multiplier affects detection sensitivity."""
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        sample_rate = 10000
        noise_std = 0.01

        # Create signal with gradual onset
        noise = np.random.randn(1000) * noise_std
        gradual_onset = np.linspace(0, 0.1, 100)  # Gradually increasing
        shock = np.sin(np.linspace(0, 10 * np.pi, 500)) * 50

        signal = np.concatenate([noise, gradual_onset, shock])

        # Lower multiplier = more sensitive (earlier detection)
        t_pre_low, idx_low = identify_t_pre(
            signal, sample_rate, noise_std, threshold_multiplier=3.0
        )
        # Higher multiplier = less sensitive (later detection)
        t_pre_high, idx_high = identify_t_pre(
            signal, sample_rate, noise_std, threshold_multiplier=6.0
        )

        # Higher threshold should detect later (higher index)
        self.assertGreater(idx_high, idx_low)

    def test_raises_on_no_shock_detected(self):
        """Test raises ValueError if no shock onset found in signal."""
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        sample_rate = 10000
        noise_std = 0.01

        # All noise, no shock
        signal = np.random.randn(10000) * noise_std

        with self.assertRaises(ValueError) as ctx:
            identify_t_pre(signal, sample_rate, noise_std)

        self.assertIn("shock onset", str(ctx.exception).lower())

    def test_raises_on_empty_signal(self):
        """Test raises ValueError on empty signal."""
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        with self.assertRaises(ValueError):
            identify_t_pre(np.array([]), sample_rate=10000, noise_floor_level=0.01)

    def test_immediate_shock_at_start(self):
        """Test handling when shock starts immediately (no pre-shock region)."""
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        sample_rate = 10000
        noise_std = 0.01

        # Signal starts with shock immediately
        shock = np.sin(np.linspace(0, 10 * np.pi, 1000)) * 50
        signal = shock

        t_pre, idx = identify_t_pre(signal, sample_rate, noise_std)

        # T_pre should be effectively zero
        self.assertAlmostEqual(t_pre, 0.0, delta=0.001)
        self.assertLessEqual(idx, 5)  # Very early index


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
