"""
Tests for instantaneous RMS computation module.
"""

import unittest

import numpy as np


class TestComputeInstantaneousRMS(unittest.TestCase):
    """Tests for compute_instantaneous_rms function."""

    def test_irms_equals_absolute_value(self):
        """Test IRMS equals absolute value per MIL-STD-810H definition."""
        from shock_pulse_analysis.core.instantaneous_rms import (
            compute_instantaneous_rms,
        )

        # a_irms(t) = sqrt(a²(t)) = |a(t)|
        signal = np.array([-5.0, -3.0, 0.0, 2.0, 4.0])
        irms = compute_instantaneous_rms(signal, remove_dc=False)

        expected = np.array([5.0, 3.0, 0.0, 2.0, 4.0])
        np.testing.assert_array_almost_equal(irms, expected)

    def test_irms_removes_dc_offset(self):
        """Test DC offset removal before IRMS computation."""
        from shock_pulse_analysis.core.instantaneous_rms import (
            compute_instantaneous_rms,
        )

        # Signal with DC offset of 10
        dc_offset = 10.0
        signal = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) + dc_offset

        irms = compute_instantaneous_rms(signal, remove_dc=True)

        # After DC removal: [-2, -1, 0, 1, 2] -> |.| = [2, 1, 0, 1, 2]
        expected = np.array([2.0, 1.0, 0.0, 1.0, 2.0])
        np.testing.assert_array_almost_equal(irms, expected)

    def test_irms_preserves_length(self):
        """Test output has same length as input."""
        from shock_pulse_analysis.core.instantaneous_rms import (
            compute_instantaneous_rms,
        )

        signal = np.random.randn(1000)
        irms = compute_instantaneous_rms(signal)

        self.assertEqual(len(irms), len(signal))

    def test_irms_always_non_negative(self):
        """Test IRMS values are always non-negative."""
        from shock_pulse_analysis.core.instantaneous_rms import (
            compute_instantaneous_rms,
        )

        np.random.seed(42)
        signal = np.random.randn(1000) * 10  # Large range

        irms = compute_instantaneous_rms(signal)

        self.assertTrue(np.all(irms >= 0))

    def test_irms_empty_signal_raises(self):
        """Test empty signal raises ValueError."""
        from shock_pulse_analysis.core.instantaneous_rms import (
            compute_instantaneous_rms,
        )

        with self.assertRaises(ValueError):
            compute_instantaneous_rms(np.array([]))


class TestFindPeakIRMS(unittest.TestCase):
    """Tests for find_peak_irms function."""

    def test_find_peak_known_location(self):
        """Test peak finding with known peak location."""
        from shock_pulse_analysis.core.instantaneous_rms import find_peak_irms

        # Create IRMS signal with known peak at index 500
        irms = np.ones(1000) * 0.1
        irms[500] = 100.0

        peak_value, peak_idx, peak_time = find_peak_irms(irms)

        self.assertAlmostEqual(peak_value, 100.0)
        self.assertEqual(peak_idx, 500)
        self.assertIsNone(peak_time)  # No sample rate provided

    def test_find_peak_with_sample_rate(self):
        """Test peak finding returns time when sample_rate provided."""
        from shock_pulse_analysis.core.instantaneous_rms import find_peak_irms

        irms = np.ones(1000) * 0.1
        irms[500] = 100.0
        sample_rate = 10000.0  # 10 kHz

        peak_value, peak_idx, peak_time = find_peak_irms(irms, sample_rate)

        self.assertEqual(peak_idx, 500)
        self.assertAlmostEqual(peak_time, 500 / sample_rate)  # 0.05 seconds

    def test_find_peak_empty_raises(self):
        """Test empty signal raises ValueError."""
        from shock_pulse_analysis.core.instantaneous_rms import find_peak_irms

        with self.assertRaises(ValueError):
            find_peak_irms(np.array([]))


class TestComputeIRMSdB(unittest.TestCase):
    """Tests for compute_irms_db function."""

    def test_irms_db_known_values(self):
        """Test dB conversion with known values."""
        from shock_pulse_analysis.core.instantaneous_rms import compute_irms_db

        # With ref=1: 10 -> 20 dB, 100 -> 40 dB, 1 -> 0 dB
        irms = np.array([1.0, 10.0, 100.0])
        irms_db = compute_irms_db(irms, reference=1.0)

        expected = np.array([0.0, 20.0, 40.0])
        np.testing.assert_array_almost_equal(irms_db, expected)

    def test_irms_db_custom_reference(self):
        """Test dB conversion with custom reference."""
        from shock_pulse_analysis.core.instantaneous_rms import compute_irms_db

        # With ref=10: 10 -> 0 dB, 100 -> 20 dB
        irms = np.array([10.0, 100.0])
        irms_db = compute_irms_db(irms, reference=10.0)

        expected = np.array([0.0, 20.0])
        np.testing.assert_array_almost_equal(irms_db, expected)

    def test_irms_db_handles_small_values(self):
        """Test that small/zero values are handled without -inf."""
        from shock_pulse_analysis.core.instantaneous_rms import compute_irms_db

        # Include zero and very small values
        irms = np.array([0.0, 1e-10, 1.0, 10.0])
        irms_db = compute_irms_db(irms, reference=1.0)

        # Should not contain -inf or NaN
        self.assertFalse(np.any(np.isinf(irms_db)))
        self.assertFalse(np.any(np.isnan(irms_db)))

    def test_irms_db_preserves_length(self):
        """Test output length matches input."""
        from shock_pulse_analysis.core.instantaneous_rms import compute_irms_db

        irms = np.abs(np.random.randn(1000))
        irms_db = compute_irms_db(irms)

        self.assertEqual(len(irms_db), len(irms))


class TestIdentifyShockRegionFromIRMS(unittest.TestCase):
    """Tests for identify_shock_region_from_irms function."""

    def test_not_implemented(self):
        """Test identify_shock_region_from_irms raises NotImplementedError."""
        from shock_pulse_analysis.core.instantaneous_rms import (
            identify_shock_region_from_irms,
        )

        irms = np.abs(np.random.randn(1000))
        with self.assertRaises(NotImplementedError):
            identify_shock_region_from_irms(irms, sample_rate=102400)

    # TODO: Add tests when implemented


if __name__ == "__main__":
    unittest.main()
