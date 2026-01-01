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
        shock = np.concatenate(
            [
                np.array([0.0]),  # zero crossing
                np.linspace(0, 50, 500),  # ramp up
                np.linspace(50, -30, 300),  # shock oscillation
                np.linspace(-30, 0, 200),
            ]
        )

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
        noise_std = 1.0  # Large noise floor

        # Signal well below threshold (threshold = 4 * noise_std = 4.0)
        # Use deterministic small values
        signal = np.ones(1000) * 0.5  # 0.5 < 4.0, so never above threshold

        with self.assertRaises(ValueError) as ctx:
            identify_t_pre(signal, sample_rate, noise_std)

        self.assertIn("shock onset", str(ctx.exception).lower())

    def test_raises_on_empty_signal(self):
        """Test raises ValueError on empty signal."""
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        with self.assertRaises(ValueError):
            identify_t_pre(
                np.array([]), sample_rate=10000, noise_floor_level=0.01
            )  # noqa: E501

    def test_immediate_shock_at_start(self):
        """Test when shock starts immediately (no pre-shock region)."""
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
            signal,
            sample_rate,
            t_pre_idx=0,
            noise_floor_level=noise_std,
            decay_db=-20.0,
        )

        # -40 dB termination (factor of 0.01)
        t_e_40db, idx_40db = identify_t_e(
            signal,
            sample_rate,
            t_pre_idx=0,
            noise_floor_level=noise_std,
            decay_db=-40.0,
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
            signal,
            sample_rate,
            t_pre_idx=0,
            noise_floor_level=noise_std,
            decay_db=-20.0,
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
            signal, sample_rate, t_pre_idx=1000, noise_floor_level=noise_std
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
            shock, sample_rate, t_pre_idx=0, noise_floor_level=noise_std
        )

        # Should return the full signal length or handle gracefully
        self.assertGreater(t_e, 0)
        self.assertGreater(end_idx, 0)


class TestIdentifyTEInterval(unittest.TestCase):
    """Tests for identify_t_E function (energy concentration duration)."""

    def test_energy_concentration_with_default_cf(self):
        """Test T_E identification with default CF=3.

        Per MIL-STD: T_E is minimum time containing |signal| > |A_pk|/CF.
        Default CF=3 means threshold = A_pk/3 (historical one-third peak).
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000  # 10 kHz

        # Create shock with peak=90, so threshold at CF=3 is 30
        # High amplitude region: 100 samples above 30
        low = np.ones(200) * 10  # Below threshold
        high = np.ones(100) * 60  # Above threshold
        low2 = np.ones(200) * 10  # Below threshold

        signal = np.concatenate([low, high, low2])

        t_E, start_idx, end_idx, threshold = identify_t_E(
            signal, sample_rate, t_pre_idx=0, t_e_idx=len(signal)
        )

        # Threshold should be max(60) / 3 = 20
        self.assertAlmostEqual(threshold, 20.0, places=2)

        # T_E should cover high amplitude region (100 samples / 10kHz = 0.01s)
        self.assertAlmostEqual(t_E, 0.01, delta=0.002)

        # Start and end indices should bracket the high region
        self.assertGreaterEqual(start_idx, 190)  # Around 200
        self.assertLessEqual(end_idx, 310)  # Around 300

    def test_custom_crest_factor(self):
        """Test T_E with custom crest factor.

        Higher CF → lower threshold → longer T_E.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000

        # Signal with peak=100
        t = np.linspace(0, 0.1, 1000)
        signal = 100 * np.exp(-t * 30) * np.sin(2 * np.pi * 100 * t)

        # With CF=3: threshold = 100/3 ≈ 33
        t_E_cf3, _, _, thresh_cf3 = identify_t_E(
            signal,
            sample_rate,
            t_pre_idx=0,
            t_e_idx=len(signal),
            crest_factor=3.0,  # noqa: E501
        )

        # With CF=5: threshold = 100/5 = 20 (lower threshold → T_E)
        t_E_cf5, _, _, thresh_cf5 = identify_t_E(
            signal,
            sample_rate,
            t_pre_idx=0,
            t_e_idx=len(signal),
            crest_factor=5.0,  # noqa: E501
        )

        # CF=5 should have lower threshold
        self.assertLess(thresh_cf5, thresh_cf3)
        # CF=5 should have longer T_E (more signal above lower threshold)
        self.assertGreater(t_E_cf5, t_E_cf3)

    def test_returns_minimum_contiguous_interval(self):
        """Test that T_E is the minimum contiguous interval.

        Per MIL-STD: T_E is the MINIMUM time containing all above-threshold
        amplitudes.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000

        # Signal with two peaks above threshold, with gap between
        # Peak 1 at samples 100-150, Peak 2 at samples 250-300
        signal = np.ones(500) * 10  # Base level
        signal[100:150] = 60  # First peak
        signal[250:300] = 60  # Second peak

        t_E, start_idx, end_idx, _ = identify_t_E(
            signal,
            sample_rate,
            t_pre_idx=0,
            t_e_idx=len(signal),
            crest_factor=3.0,  # threshold = 60/3 = 20
        )

        # T_E should span from first to last above-threshold sample
        # That's from 100 to 300 = 200 samples = 0.02s
        self.assertAlmostEqual(t_E, 0.02, delta=0.003)
        self.assertAlmostEqual(start_idx, 100, delta=5)
        self.assertAlmostEqual(end_idx, 300, delta=5)

    def test_respects_te_bounds(self):
        """Test that T_E is computed only within T_e region."""
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000

        # Full signal with shock in middle
        pre = np.ones(200) * 5  # Pre-shock
        shock = np.ones(100) * 80  # Shock region
        post = np.ones(200) * 5  # Post-shock

        signal = np.concatenate([pre, shock, post])

        # Only consider the shock region
        t_E, start_idx, end_idx, _ = identify_t_E(
            signal, sample_rate, t_pre_idx=200, t_e_idx=300
        )

        # T_E should only span the shock region
        self.assertGreaterEqual(start_idx, 200)
        self.assertLessEqual(end_idx, 300)

    def test_returns_threshold_value(self):
        """Test that function returns the computed threshold."""
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000
        signal = np.concatenate(
            [
                np.ones(100) * 10,
                np.ones(50) * 60,  # Peak = 60
                np.ones(100) * 10,
            ]
        )

        _, _, _, threshold = identify_t_E(
            signal,
            sample_rate,
            t_pre_idx=0,
            t_e_idx=len(signal),
            crest_factor=4.0,  # noqa: E501
        )

        # Threshold should be A_pk / CF = 60 / 4 = 15
        self.assertAlmostEqual(threshold, 15.0, places=2)

    def test_no_signal_above_threshold(self):
        """Test handling when no signal exceeds threshold."""
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000

        # Low amplitude signal
        signal = np.ones(500) * 5

        # With low amplitude, threshold will be high relative to signal
        # This shouldn't crash - should return minimal/zero T_E
        t_E, start_idx, end_idx, _ = identify_t_E(
            signal,
            sample_rate,
            t_pre_idx=0,
            t_e_idx=len(signal),
            crest_factor=3.0,  # noqa: E501
        )

        # T_E should be 0 or minimal since all signal is at same level
        self.assertGreaterEqual(t_E, 0.0)


class TestIdentifyTPost(unittest.TestCase):
    """Tests for identify_t_post function."""

    def test_post_shock_approaches_noise_floor(self):
        """Test T_post identification when signal decays to noise floor.

        Per MIL-STD: T_post is from shock termination until signal approaches
        noise floor level.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_post

        sample_rate = 10000  # 10 kHz
        noise_std = 0.01

        # Create post-shock region: decaying then noise
        # Decay from shock level to noise floor over 500 samples (0.05s)
        t = np.linspace(0, 0.1, 1000)
        decay = 10 * np.exp(-t * 30)  # Decaying from 10
        noise = np.random.randn(2000) * noise_std

        signal = np.concatenate([decay, noise])

        t_post = identify_t_post(
            signal, sample_rate, t_e_idx=0, noise_floor_level=noise_std
        )

        # T_post should be the total duration (signal doesn't reach noise
        # during decay, but rest is noise)
        self.assertGreater(t_post, 0)
        # Should be between 0.05s (decay settles) and 0.3s (full signal)
        self.assertLess(t_post, 0.35)

    def test_tolerance_multiplier_affects_approach(self):
        """Test tolerance_multiplier affects when signal 'approaches' floor.

        Higher multiplier = higher threshold = earlier "approach".
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_post

        sample_rate = 10000
        noise_std = 0.01

        # Create decaying signal that reaches different levels at times
        # This signal decays from 5 to near zero over 0.5s
        t = np.linspace(0, 0.5, 5000)
        # Decay so that signal crosses various thresholds at different times
        signal = 0.5 * np.exp(-t * 8)  # Decays from 0.5 to ~0.01 over 0.5s

        # At t=0.2s (~sample 2000): signal ≈ 0.5 * exp(-1.6) ≈ 0.10
        # At t=0.4s (~sample 4000): signal ≈ 0.5 * exp(-3.2) ≈ 0.02

        # Lower tolerance (stricter): threshold = 0.01 * 1.5 = 0.015
        # Signal must decay to 0.015, which happens late
        t_post_low = identify_t_post(
            signal,
            sample_rate,
            t_e_idx=0,
            noise_floor_level=noise_std,
            tolerance_multiplier=1.5,
        )

        # Higher tolerance (more lenient): threshold = 0.01 * 10 = 0.1
        # Signal reaches 0.1 earlier (around t=0.2s)
        t_post_high = identify_t_post(
            signal,
            sample_rate,
            t_e_idx=0,
            noise_floor_level=noise_std,
            tolerance_multiplier=10.0,
        )

        # Higher tolerance should give shorter T_post
        self.assertLess(t_post_high, t_post_low)

    def test_signal_never_reaches_noise_floor(self):
        """Test handling when signal never decays to noise floor.

        Per MIL-STD: Shocks seldom decay to pre-shock noise floor levels.
        """
        from shock_pulse_analysis.core.time_intervals import identify_t_post

        sample_rate = 10000
        noise_std = 0.001

        # Signal that stays elevated
        signal = np.ones(2000) * 0.5  # Much higher than noise floor

        t_post = identify_t_post(
            signal, sample_rate, t_e_idx=0, noise_floor_level=noise_std
        )

        # Should return full signal duration
        expected_duration = len(signal) / sample_rate
        self.assertAlmostEqual(t_post, expected_duration, delta=0.001)

    def test_t_e_idx_starting_point(self):
        """Test that T_post is measured from t_e_idx."""
        from shock_pulse_analysis.core.time_intervals import identify_t_post

        sample_rate = 10000
        noise_std = 0.01

        # Pre-shock and shock regions (should be ignored)
        pre_and_shock = np.ones(2000) * 50

        # Post-shock: noise floor immediately
        post_shock = np.random.randn(1000) * noise_std

        signal = np.concatenate([pre_and_shock, post_shock])

        t_post = identify_t_post(
            signal, sample_rate, t_e_idx=2000, noise_floor_level=noise_std
        )

        # T_post should be from index 2000 to end
        # Since it's already at noise floor, T_post should be minimal or
        # the full post-shock duration
        self.assertGreater(t_post, 0)
        self.assertLessEqual(t_post, 0.15)  # ~1000 samples / 10000 Hz

    def test_empty_post_shock_region(self):
        """Test when t_e_idx is at end of signal (no post-shock)."""
        from shock_pulse_analysis.core.time_intervals import identify_t_post

        sample_rate = 10000
        signal = np.ones(1000) * 50

        # t_e_idx at end of signal
        t_post = identify_t_post(
            signal, sample_rate, t_e_idx=len(signal), noise_floor_level=0.01
        )

        # T_post should be 0 (no post-shock region)
        self.assertEqual(t_post, 0.0)


class TestComputeAllIntervals(unittest.TestCase):
    """Tests for compute_all_intervals function."""

    def _create_simple_shock_signal(
        self, sample_rate=10000, t_pre=0.1, t_shock=0.05, t_post=0.2
    ):
        """Create a simple shock signal for testing.

        Returns signal with pre-shock noise, shock pulse, and post-shock decay.
        """
        noise_std = 0.01

        # Pre-shock noise
        pre_samples = int(t_pre * sample_rate)
        pre_shock = np.random.randn(pre_samples) * noise_std

        # Shock pulse: decaying sinusoid
        shock_samples = int(t_shock * sample_rate)
        t = np.linspace(0, t_shock, shock_samples)
        shock = 50 * np.exp(-t * 30) * np.sin(2 * np.pi * 200 * t)

        # Post-shock decay to noise floor
        post_samples = int(t_post * sample_rate)
        t_post_arr = np.linspace(0, t_post, post_samples)
        post_shock = 5 * np.exp(-t_post_arr * 20)
        # Add noise to post-shock
        post_shock += np.random.randn(post_samples) * noise_std

        signal = np.concatenate([pre_shock, shock, post_shock])
        return signal, noise_std

    def test_returns_shock_intervals_dataclass(self):
        """Test that compute_all_intervals returns ShockIntervals."""
        from shock_pulse_analysis.core.time_intervals import (
            ShockIntervals,
            compute_all_intervals,
        )

        signal, _ = self._create_simple_shock_signal()
        sample_rate = 10000

        result = compute_all_intervals(signal, sample_rate)

        self.assertIsInstance(result, ShockIntervals)

    def test_identifies_all_intervals(self):
        """Test that all four time intervals are identified."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        signal, _ = self._create_simple_shock_signal()
        sample_rate = 10000

        result = compute_all_intervals(signal, sample_rate)

        # All intervals should be positive
        self.assertGreater(result.t_pre, 0)
        self.assertGreater(result.t_e, 0)
        self.assertGreater(result.t_E, 0)
        self.assertGreater(result.t_post, 0)

    def test_t_pre_close_to_expected(self):
        """Test T_pre is approximately correct."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        signal, _ = self._create_simple_shock_signal(t_pre=0.1)
        sample_rate = 10000

        result = compute_all_intervals(signal, sample_rate)

        # T_pre should be close to 0.1s
        self.assertAlmostEqual(result.t_pre, 0.1, delta=0.02)

    def test_t_E_within_t_e(self):
        """Test that T_E is contained within T_e."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        signal, _ = self._create_simple_shock_signal()
        sample_rate = 10000

        result = compute_all_intervals(signal, sample_rate)

        # T_E should be less than or equal to T_e
        self.assertLessEqual(result.t_E, result.t_e)
        # T_E start should be at or after T_pre end
        self.assertGreaterEqual(result.t_E_start_idx, result.t_pre_idx)
        # T_E end should be at or before T_e end
        self.assertLessEqual(result.t_E_end_idx, result.t_e_idx)

    def test_includes_peak_info(self):
        """Test that peak amplitude and index are included."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        signal, _ = self._create_simple_shock_signal()
        sample_rate = 10000

        result = compute_all_intervals(signal, sample_rate)

        # Peak amplitude should be positive
        self.assertGreater(result.peak_amplitude, 0)
        # Peak index should be within shock region
        self.assertGreaterEqual(result.peak_idx, result.t_pre_idx)

    def test_config_override_crest_factor(self):
        """Test config can override crest factor."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        signal, _ = self._create_simple_shock_signal()
        sample_rate = 10000

        # Custom CF
        config = {"crest_factor": 5.0}
        result_custom = compute_all_intervals(
            signal, sample_rate, config=config
        )  # noqa: E501

        # Verify CF override was applied
        self.assertEqual(result_custom.crest_factor, 5.0)

    def test_raises_on_empty_signal(self):
        """Test raises ValueError on empty signal."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        with self.assertRaises(ValueError):
            compute_all_intervals(np.array([]), sample_rate=10000)

    def test_indices_are_consistent(self):
        """Test that indices form a consistent timeline."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        signal, _ = self._create_simple_shock_signal()
        sample_rate = 10000

        result = compute_all_intervals(signal, sample_rate)

        # Timeline: 0 -> t_pre_idx -> t_e_idx -> end
        self.assertGreater(result.t_pre_idx, 0)  # Some pre-shock
        self.assertGreater(result.t_e_idx, result.t_pre_idx)  # Shock after pre

        # T_E should be within shock region
        self.assertGreaterEqual(result.t_E_start_idx, result.t_pre_idx)
        self.assertLessEqual(result.t_E_end_idx, result.t_e_idx)


class TestEdgeCases(unittest.TestCase):
    """Tests for edge cases across all time interval functions."""

    def test_identify_t_pre_no_zero_crossing(self):
        """Test T_pre when no zero crossing found before shock."""
        from shock_pulse_analysis.core.time_intervals import identify_t_pre

        sample_rate = 10000
        noise_std = 0.01

        # Signal that goes directly from noise to shock without crossing zero
        # Use all positive noise
        noise = np.abs(np.random.randn(1000)) * noise_std + 0.001
        shock = np.ones(500) * 50  # All positive shock

        signal = np.concatenate([noise, shock])

        t_pre, idx = identify_t_pre(signal, sample_rate, noise_std)

        # Should still detect the shock onset
        self.assertGreater(idx, 0)

    def test_identify_t_e_empty_shock_region(self):
        """Test T_e with empty shock region."""
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000
        signal = np.random.randn(1000) * 0.01

        # t_pre_idx at end of signal
        t_e, end_idx = identify_t_e(
            signal, sample_rate, t_pre_idx=len(signal), noise_floor_level=0.01
        )

        # Should return zero duration
        self.assertEqual(t_e, 0.0)
        self.assertEqual(end_idx, len(signal))

    def test_identify_t_e_zero_peak(self):
        """Test T_e when signal peak is zero."""
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000
        signal = np.zeros(1000)  # All zeros

        t_e, end_idx = identify_t_e(
            signal, sample_rate, t_pre_idx=0, noise_floor_level=0.01
        )

        # Should return zero duration
        self.assertEqual(t_e, 0.0)

    def test_identify_t_e_signal_below_threshold(self):
        """Test T_e when signal never exceeds termination threshold."""
        from shock_pulse_analysis.core.time_intervals import identify_t_e

        sample_rate = 10000
        noise_std = 0.1  # High noise floor

        # Very small signal
        signal = np.random.randn(1000) * 0.001

        t_e, end_idx = identify_t_e(
            signal, sample_rate, t_pre_idx=0, noise_floor_level=noise_std
        )

        # Should return zero or minimal duration
        self.assertGreaterEqual(t_e, 0.0)

    def test_identify_t_E_empty_region(self):
        """Test T_E with empty shock region."""
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000
        signal = np.random.randn(1000) * 0.01

        # t_pre_idx == t_e_idx (empty region)
        t_E, start_idx, end_idx, threshold = identify_t_E(
            signal, sample_rate, t_pre_idx=500, t_e_idx=500
        )

        # Should return zero duration
        self.assertEqual(t_E, 0.0)

    def test_identify_t_E_zero_peak(self):
        """Test T_E when signal is all zeros."""
        from shock_pulse_analysis.core.time_intervals import identify_t_E

        sample_rate = 10000
        signal = np.zeros(1000)

        t_E, start_idx, end_idx, threshold = identify_t_E(
            signal, sample_rate, t_pre_idx=0, t_e_idx=1000
        )

        # Should return zero duration
        self.assertEqual(t_E, 0.0)

    def test_identify_t_post_already_at_noise_floor(self):
        """Test T_post when signal starts at noise floor."""
        from shock_pulse_analysis.core.time_intervals import identify_t_post

        sample_rate = 10000
        noise_std = 1.0  # Use larger noise floor

        # Signal well below noise floor level (deterministic, not random)
        signal = np.ones(1000) * noise_std * 0.1  # 10% of noise floor

        t_post = identify_t_post(
            signal,
            sample_rate,
            t_e_idx=0,
            noise_floor_level=noise_std,
            tolerance_multiplier=1.5,
        )

        # Since signal is below threshold (1.5 * noise_std), the function
        # should see no samples above threshold and return full duration
        expected = len(signal) / sample_rate
        self.assertAlmostEqual(t_post, expected, places=3)

    def test_compute_all_intervals_zero_noise_floor_fallback(self):
        """Test compute_all_intervals with zero initial noise."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        sample_rate = 10000

        # Start with zeros, then shock
        zeros = np.zeros(100)
        shock = np.sin(np.linspace(0, 10 * np.pi, 500)) * 50
        post = np.random.randn(400) * 0.01

        signal = np.concatenate([zeros, shock, post])

        result = compute_all_intervals(signal, sample_rate)

        # Should handle gracefully
        self.assertIsNotNone(result)
        self.assertGreater(result.peak_amplitude, 0)

    def test_compute_all_intervals_short_shock_region(self):
        """Test compute_all_intervals with very short shock region."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        sample_rate = 10000

        # Very short signal - should use default CF
        noise = np.random.randn(100) * 0.01
        shock = np.array([0.0, 50.0, -30.0, 10.0, 0.0])  # Just 5 samples
        post = np.random.randn(100) * 0.01

        signal = np.concatenate([noise, shock, post])

        result = compute_all_intervals(signal, sample_rate)

        # Should use default CF=3 due to short region
        self.assertEqual(result.crest_factor, 3.0)

    def test_compute_all_intervals_empty_shock_region_peak(self):
        """Test compute_all_intervals when shock region is very small."""
        from shock_pulse_analysis.core.time_intervals import (  # noqa
            compute_all_intervals,
        )

        sample_rate = 10000

        # Build signal where shock detection might find very small region
        noise = np.random.randn(500) * 0.01
        # Single spike
        spike = np.array([100.0])
        post = np.random.randn(500) * 0.01

        signal = np.concatenate([noise, spike, post])

        result = compute_all_intervals(signal, sample_rate)

        # Should handle gracefully
        self.assertGreater(result.peak_amplitude, 0)


if __name__ == "__main__":
    unittest.main()
