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

    def test_shock_duration_with_clear_termination(self):
        """Test T_e detection with clear shock termination.

        Signal: shock that decays to below threshold after ~0.05s.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000  # 10 kHz
        noise_std = 0.01

        # Create shock signal with exponential decay
        # Duration ~500 samples = 0.05s at 10kHz
        t_shock = np.linspace(0, 0.1, 1000)
        shock = 50 * np.exp(-t_shock * 50) * np.sin(2 * np.pi * 100 * t_shock)

        # Add post-shock noise
        post_shock = np.random.randn(5000) * noise_std

        signal = np.concatenate([shock, post_shock])

        t_e, end_idx = identify_t_e(
            signal, sample_rate, t_pre_idx=0, noise_floor_level=noise_std
        )

        # Shock should terminate somewhere in the decaying region
        # With -20dB decay from peak, should be ~0.05-0.1s
        self.assertGreater(t_e, 0.01)
        self.assertLess(t_e, 0.2)
        # End index should be between start and middle of signal
        self.assertGreater(end_idx, 100)
        self.assertLess(end_idx, 3000)

    def test_decay_db_parameter(self):
        """Test that decay_db parameter affects termination detection.

        Lower decay_db (e.g., -40dB) should give longer T_e than -20dB.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000
        noise_std = 0.01

        # Create shock with slow decay
        t = np.linspace(0, 0.5, 5000)
        shock = 50 * np.exp(-t * 20) * np.sin(2 * np.pi * 50 * t)
        post_shock = np.random.randn(5000) * noise_std

        signal = np.concatenate([shock, post_shock])

        # -20 dB termination (factor of 0.1)
        t_e_20db, idx_20db = identify_t_e(
            signal, sample_rate, t_pre_idx=0,
            noise_floor_level=noise_std, decay_db=-20.0
        )

        # -40 dB termination (factor of 0.01)
        t_e_40db, idx_40db = identify_t_e(
            signal, sample_rate, t_pre_idx=0,
            noise_floor_level=noise_std, decay_db=-40.0
        )

        # -40dB should give longer duration than -20dB
        self.assertGreater(t_e_40db, t_e_20db)
        self.assertGreater(idx_40db, idx_20db)

    def test_uses_irms_for_termination(self):
        """Test that termination is based on instantaneous RMS decay.

        Per MIL-STD: Termination where irms decays to specified dB below peak.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000
        noise_std = 0.001

        # Create shock: peak of 100, decays exponentially
        t = np.linspace(0, 0.3, 3000)
        peak_amp = 100
        shock = peak_amp * np.exp(-t * 30) * np.sin(2 * np.pi * 100 * t)
        post = np.random.randn(3000) * noise_std

        signal = np.concatenate([shock, post])

        t_e, end_idx = identify_t_e(
            signal, sample_rate, t_pre_idx=0,
            noise_floor_level=noise_std, decay_db=-20.0
        )

        # -20dB means 10% of peak amplitude
        # The irms at termination should be around 10 (100 * 0.1)
        irms_at_termination = np.abs(signal[end_idx])
        expected_threshold = peak_amp * 10 ** (-20 / 20)  # 10

        # Check that termination is in the right ballpark
        # Allow some tolerance since we're looking for last crossing
        self.assertLess(irms_at_termination, expected_threshold * 2)

    def test_respects_t_pre_idx(self):
        """Test that T_e calculation starts from t_pre_idx."""
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000
        noise_std = 0.01

        # Pre-shock noise
        pre_shock = np.random.randn(1000) * noise_std
        # Shock
        t = np.linspace(0, 0.2, 2000)
        shock = 50 * np.exp(-t * 30) * np.sin(2 * np.pi * 100 * t)
        # Post-shock
        post = np.random.randn(2000) * noise_std

        signal = np.concatenate([pre_shock, shock, post])

        t_e, end_idx = identify_t_e(
            signal, sample_rate, t_pre_idx=1000,
            noise_floor_level=noise_std
        )

        # T_e should be duration from index 1000 to termination
        # End index should be > t_pre_idx
        self.assertGreater(end_idx, 1000)
        # T_e in seconds should match (end_idx - t_pre_idx) / sample_rate
        expected_t_e = (end_idx - 1000) / sample_rate
        self.assertAlmostEqual(t_e, expected_t_e, places=6)

    def test_handles_signal_that_never_decays_to_threshold(self):
        """Test handling when signal doesn't decay to threshold level.

        Should return termination at end of signal or reasonable estimate.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000
        noise_std = 0.01

        # Shock that remains high throughout
        shock = np.sin(np.linspace(0, 20 * np.pi, 2000)) * 50

        t_e, end_idx = identify_t_e(
            shock, sample_rate, t_pre_idx=0,
            noise_floor_level=noise_std
        )

        # Should return the full signal length or handle gracefully
        self.assertGreater(t_e, 0)
        self.assertGreater(end_idx, 0)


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
