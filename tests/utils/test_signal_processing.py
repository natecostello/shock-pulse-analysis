"""
Tests for signal processing utility module.
"""

import unittest

import numpy as np


class TestRemoveDCOffset(unittest.TestCase):
    """Tests for remove_dc_offset function."""

    def test_removes_mean_offset(self):
        """Test that mean method removes DC offset correctly."""
        from shock_pulse_analysis.utils.signal_processing import remove_dc_offset

        # Signal with known DC offset
        dc_offset = 5.0
        signal = np.sin(np.linspace(0, 4 * np.pi, 1000)) + dc_offset

        result = remove_dc_offset(signal, method="mean")

        self.assertAlmostEqual(np.mean(result), 0.0, places=10)
        # Signal shape should be preserved
        self.assertEqual(len(result), len(signal))

    def test_removes_median_offset(self):
        """Test that median method removes DC offset correctly."""
        from shock_pulse_analysis.utils.signal_processing import remove_dc_offset

        # Signal with DC offset and some outliers
        dc_offset = 3.0
        signal = np.sin(np.linspace(0, 4 * np.pi, 1000)) + dc_offset
        signal[500] = 100.0  # Add outlier

        result = remove_dc_offset(signal, method="median")

        # Median should be close to zero (outlier shouldn't affect much)
        self.assertAlmostEqual(np.median(result), 0.0, places=1)

    def test_removes_linear_trend(self):
        """Test that linear method removes linear trend."""
        from shock_pulse_analysis.utils.signal_processing import remove_dc_offset

        # Signal with linear trend
        t = np.linspace(0, 1, 1000)
        signal = 2 * t + 5 + np.sin(2 * np.pi * 10 * t) * 0.1

        result = remove_dc_offset(signal, method="linear")

        # Linear trend should be removed, leaving oscillation around zero
        self.assertLess(np.abs(np.mean(result)), 0.1)

    def test_preserves_signal_shape(self):
        """Test that DC removal preserves signal shape/variance."""
        from shock_pulse_analysis.utils.signal_processing import remove_dc_offset

        signal = np.sin(np.linspace(0, 4 * np.pi, 1000)) + 10.0
        original_std = np.std(signal)

        result = remove_dc_offset(signal, method="mean")

        # Standard deviation should be preserved
        self.assertAlmostEqual(np.std(result), original_std, places=10)

    def test_empty_signal_raises_error(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import remove_dc_offset

        signal = np.array([])
        with self.assertRaises(ValueError):
            remove_dc_offset(signal)

    def test_invalid_method_raises_error(self):
        """Test that invalid method raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import remove_dc_offset

        signal = np.random.randn(100)
        with self.assertRaises(ValueError):
            remove_dc_offset(signal, method="invalid")


class TestIntegrateSignal(unittest.TestCase):
    """Tests for integrate_signal function."""

    def test_constant_signal_produces_linear_ramp(self):
        """Test that integrating constant signal produces linear ramp."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        # Constant signal of value 1.0
        sample_rate = 1000.0
        duration = 1.0
        signal = np.ones(int(sample_rate * duration))

        result = integrate_signal(signal, sample_rate, remove_dc=False)

        # Integral of constant 1.0 should be approximately t (linear ramp)
        expected_final = duration  # Integral from 0 to 1 of 1.0 dt = 1.0
        self.assertAlmostEqual(result[-1], expected_final, places=2)

    def test_sine_integral_is_negative_cosine(self):
        """Test that integral of sine is close to -cosine."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        # sin(t) integrates to -cos(t) + C
        sample_rate = 10000.0
        duration = 2 * np.pi
        t = np.linspace(0, duration, int(sample_rate * duration))
        signal = np.sin(t)

        result = integrate_signal(signal, sample_rate, remove_dc=False)

        # Expected: -cos(t) + 1 (since -cos(0) + C = 0 -> C = 1)
        expected = -np.cos(t) + 1
        # Check correlation is high
        correlation = np.corrcoef(result, expected)[0, 1]
        self.assertGreater(correlation, 0.99)

    def test_cumtrapz_method(self):
        """Test trapezoidal integration method."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        sample_rate = 1000.0
        signal = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

        result = integrate_signal(signal, sample_rate, method="cumtrapz",
                                  remove_dc=False)

        # Trapezoidal: areas = [0.5, 1.5, 2.5, 3.5] / sample_rate
        # Cumulative: [0.0005, 0.002, 0.0045, 0.008]
        self.assertEqual(len(result), len(signal))

    def test_remove_dc_option(self):
        """Test that remove_dc option centers the result."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        sample_rate = 1000.0
        signal = np.ones(1000)  # Constant signal

        result_with_dc = integrate_signal(signal, sample_rate, remove_dc=False)
        result_no_dc = integrate_signal(signal, sample_rate, remove_dc=True)

        # With DC removed, mean should be close to zero
        self.assertAlmostEqual(np.mean(result_no_dc), 0.0, places=5)
        # Without DC removal, mean should be positive
        self.assertGreater(np.mean(result_with_dc), 0)

    def test_empty_signal_raises_error(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        signal = np.array([])
        with self.assertRaises(ValueError):
            integrate_signal(signal, sample_rate=1000.0)

    def test_invalid_sample_rate_raises_error(self):
        """Test that invalid sample rate raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        signal = np.random.randn(100)
        with self.assertRaises(ValueError):
            integrate_signal(signal, sample_rate=0.0)
        with self.assertRaises(ValueError):
            integrate_signal(signal, sample_rate=-100.0)

    def test_invalid_method_raises_error(self):
        """Test that invalid method raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        signal = np.random.randn(100)
        with self.assertRaises(ValueError):
            integrate_signal(signal, sample_rate=1000.0, method="invalid")

    def test_cumsum_method(self):
        """Test cumsum integration method."""
        from shock_pulse_analysis.utils.signal_processing import integrate_signal

        signal = np.ones(100)  # constant signal
        sample_rate = 100.0

        result = integrate_signal(signal, sample_rate, method="cumsum", remove_dc=False)

        # Should be cumulative sum * dt = [0.01, 0.02, 0.03, ...]
        expected = np.arange(1, 101) / sample_rate
        np.testing.assert_array_almost_equal(result, expected, decimal=5)


class TestApplyBandpassFilter(unittest.TestCase):
    """Tests for apply_bandpass_filter function."""

    def test_not_implemented(self):
        """Test apply_bandpass_filter raises NotImplementedError."""
        from shock_pulse_analysis.utils.signal_processing import apply_bandpass_filter

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            apply_bandpass_filter(
                signal, sample_rate=102400, low_freq=10, high_freq=5000
            )

    # TODO: Add tests when implemented


class TestApplyHighpassFilter(unittest.TestCase):
    """Tests for apply_highpass_filter function."""

    def test_removes_low_frequency_content(self):
        """Test that highpass filter removes low frequency components."""
        from shock_pulse_analysis.utils.signal_processing import apply_highpass_filter

        sample_rate = 10000.0
        t = np.linspace(0, 1.0, int(sample_rate))
        # Mixed signal: low (2 Hz) + high (500 Hz)
        low_freq_component = 10.0 * np.sin(2 * np.pi * 2 * t)
        high_freq_component = 1.0 * np.sin(2 * np.pi * 500 * t)
        signal = low_freq_component + high_freq_component

        # Apply highpass with 50 Hz cutoff
        filtered = apply_highpass_filter(signal, sample_rate, cutoff_freq=50.0)

        # High frequency component should remain, low frequency attenuated
        # Check by comparing RMS - filtered should be much smaller than original
        original_rms = np.sqrt(np.mean(signal**2))
        filtered_rms = np.sqrt(np.mean(filtered**2))

        # Filtered RMS should be closer to the high freq component RMS (~0.707)
        self.assertLess(filtered_rms, original_rms * 0.5)

    def test_preserves_high_frequency_content(self):
        """Test that highpass filter preserves high frequency signal."""
        from shock_pulse_analysis.utils.signal_processing import apply_highpass_filter

        sample_rate = 10000.0
        t = np.linspace(0, 1.0, int(sample_rate))
        # Pure high frequency signal (500 Hz)
        signal = np.sin(2 * np.pi * 500 * t)

        # Apply highpass with 50 Hz cutoff
        filtered = apply_highpass_filter(signal, sample_rate, cutoff_freq=50.0)

        # Signal should be largely preserved (correlation should be high)
        # Trim edges to avoid filter transient effects
        trim = 500
        correlation = np.corrcoef(
            signal[trim:-trim], filtered[trim:-trim]
        )[0, 1]
        self.assertGreater(correlation, 0.9)

    def test_filter_order_parameter(self):
        """Test that filter order affects steepness."""
        from shock_pulse_analysis.utils.signal_processing import apply_highpass_filter

        sample_rate = 10000.0
        t = np.linspace(0, 1.0, int(sample_rate))
        # Signal at cutoff frequency - affected by filter order
        signal = np.sin(2 * np.pi * 50 * t)

        filtered_low_order = apply_highpass_filter(
            signal, sample_rate, cutoff_freq=50.0, order=2
        )
        filtered_high_order = apply_highpass_filter(
            signal, sample_rate, cutoff_freq=50.0, order=6
        )

        # Both should attenuate at cutoff, but differently
        # At least verify they run without error
        self.assertEqual(len(filtered_low_order), len(signal))
        self.assertEqual(len(filtered_high_order), len(signal))

    def test_empty_signal_raises_error(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import apply_highpass_filter

        signal = np.array([])
        with self.assertRaises(ValueError):
            apply_highpass_filter(signal, sample_rate=1000.0, cutoff_freq=10.0)

    def test_invalid_cutoff_raises_error(self):
        """Test that cutoff above Nyquist raises error."""
        from shock_pulse_analysis.utils.signal_processing import apply_highpass_filter

        signal = np.random.randn(1000)
        # Cutoff at 600 Hz is above Nyquist (500 Hz) for 1000 Hz sample rate
        with self.assertRaises(ValueError):
            apply_highpass_filter(signal, sample_rate=1000.0, cutoff_freq=600.0)

    def test_negative_cutoff_raises_error(self):
        """Test that negative cutoff frequency raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import apply_highpass_filter

        signal = np.random.randn(1000)
        with self.assertRaises(ValueError):
            apply_highpass_filter(signal, sample_rate=1000.0, cutoff_freq=-10.0)
        with self.assertRaises(ValueError):
            apply_highpass_filter(signal, sample_rate=1000.0, cutoff_freq=0.0)


class TestResampleSignal(unittest.TestCase):
    """Tests for resample_signal function."""

    def test_not_implemented(self):
        """Test resample_signal raises NotImplementedError."""
        from shock_pulse_analysis.utils.signal_processing import resample_signal

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            resample_signal(signal, original_rate=50000, target_rate=102400)

    # TODO: Add tests when implemented


class TestComputeFFT(unittest.TestCase):
    """Tests for compute_fft function."""

    def test_not_implemented(self):
        """Test compute_fft raises NotImplementedError."""
        from shock_pulse_analysis.utils.signal_processing import compute_fft

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            compute_fft(signal, sample_rate=102400)

    # TODO: Add tests when implemented


class TestFindZeroCrossings(unittest.TestCase):
    """Tests for find_zero_crossings function."""

    def test_sine_wave_crossings(self):
        """Test that sine wave has correct number of zero crossings."""
        from shock_pulse_analysis.utils.signal_processing import find_zero_crossings

        # 10 Hz sine wave for 1 second at 1000 Hz = 1000 samples
        sample_rate = 1000.0
        t = np.linspace(0, 1.0, int(sample_rate), endpoint=False)
        signal = np.sin(2 * np.pi * 10 * t)  # 10 Hz

        crossings = find_zero_crossings(signal, threshold=0.0)

        # 10 Hz signal has ~20 zero crossings per second (up and down)
        # May be 19-20 depending on phase alignment
        self.assertGreaterEqual(len(crossings), 19)
        self.assertLessEqual(len(crossings), 20)

    def test_crossing_indices_accuracy(self):
        """Test that crossing indices are accurate."""
        from shock_pulse_analysis.utils.signal_processing import find_zero_crossings

        # Create simple signal: [-1, 1, -1, 1]
        signal = np.array([-1.0, 1.0, -1.0, 1.0])

        crossings = find_zero_crossings(signal, threshold=0.0)

        # Crossings occur between indices 0-1, 1-2, 2-3
        # Return index where crossing happens (after the transition)
        self.assertEqual(len(crossings), 3)
        np.testing.assert_array_equal(crossings, [0, 1, 2])

    def test_custom_threshold(self):
        """Test crossing detection at non-zero threshold."""
        from shock_pulse_analysis.utils.signal_processing import find_zero_crossings

        # Signal that clearly crosses threshold=1.0
        signal = np.array([0.0, 0.5, 1.5, 2.0, 1.5, 0.5, 0.0])

        # Crossings at threshold=1.0: between 0.5->1.5 and 1.5->0.5
        crossings = find_zero_crossings(signal, threshold=1.0)

        # Should have 2 crossings
        self.assertEqual(len(crossings), 2)

    def test_no_crossings(self):
        """Test signal with no crossings returns empty array."""
        from shock_pulse_analysis.utils.signal_processing import find_zero_crossings

        signal = np.array([1.0, 2.0, 3.0, 4.0])  # All positive

        crossings = find_zero_crossings(signal, threshold=0.0)

        self.assertEqual(len(crossings), 0)

    def test_empty_signal_raises_error(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import find_zero_crossings

        signal = np.array([])

        with self.assertRaises(ValueError):
            find_zero_crossings(signal)


class TestComputeMovingAverage(unittest.TestCase):
    """Tests for compute_moving_average function."""

    def test_reduces_noise_variance(self):
        """Test that moving average reduces signal variance."""
        from shock_pulse_analysis.utils.signal_processing import compute_moving_average

        np.random.seed(42)
        noise = np.random.randn(1000)

        smoothed = compute_moving_average(noise, window_size=10)

        # Variance should be reduced
        self.assertLess(np.var(smoothed), np.var(noise))

    def test_preserves_constant_signal(self):
        """Test that constant signal is unchanged."""
        from shock_pulse_analysis.utils.signal_processing import compute_moving_average

        signal = np.ones(100) * 5.0

        smoothed = compute_moving_average(signal, window_size=10)

        np.testing.assert_array_almost_equal(smoothed, signal)

    def test_output_same_length(self):
        """Test that output has same length as input."""
        from shock_pulse_analysis.utils.signal_processing import compute_moving_average

        signal = np.random.randn(100)

        smoothed = compute_moving_average(signal, window_size=10)

        self.assertEqual(len(smoothed), len(signal))

    def test_window_size_one_returns_original(self):
        """Test that window_size=1 returns original signal."""
        from shock_pulse_analysis.utils.signal_processing import compute_moving_average

        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        smoothed = compute_moving_average(signal, window_size=1)

        np.testing.assert_array_almost_equal(smoothed, signal)

    def test_empty_signal_raises_error(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.utils.signal_processing import compute_moving_average

        signal = np.array([])

        with self.assertRaises(ValueError):
            compute_moving_average(signal, window_size=5)

    def test_invalid_window_size_raises_error(self):
        """Test that invalid window size raises error."""
        from shock_pulse_analysis.utils.signal_processing import compute_moving_average

        signal = np.random.randn(100)

        with self.assertRaises(ValueError):
            compute_moving_average(signal, window_size=0)

        with self.assertRaises(ValueError):
            compute_moving_average(signal, window_size=-5)


if __name__ == "__main__":
    unittest.main()
