"""
Tests for instantaneous RMS computation module.
"""

import unittest

import numpy as np


class TestComputeInstantaneousRMS(unittest.TestCase):
    """Tests for compute_instantaneous_rms function."""

    def test_not_implemented(self):
        """Test compute_instantaneous_rms raises NotImplementedError."""
        from shock_pulse_analysis.core.instantaneous_rms import (
            compute_instantaneous_rms,
        )

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            compute_instantaneous_rms(signal)

    # TODO: Add tests when implemented
    # def test_irms_basic(self):
    #     """Test basic IRMS computation (should equal abs value)."""
    #     pass
    #
    # def test_dc_removal(self):
    #     """Test DC removal option."""
    #     pass


class TestFindPeakIRMS(unittest.TestCase):
    """Tests for find_peak_irms function."""

    def test_not_implemented(self):
        """Test find_peak_irms raises NotImplementedError."""
        from shock_pulse_analysis.core.instantaneous_rms import find_peak_irms

        irms = np.abs(np.random.randn(1000))
        with self.assertRaises(NotImplementedError):
            find_peak_irms(irms)

    # TODO: Add tests when implemented


class TestComputeIRMSdB(unittest.TestCase):
    """Tests for compute_irms_db function."""

    def test_not_implemented(self):
        """Test compute_irms_db raises NotImplementedError."""
        from shock_pulse_analysis.core.instantaneous_rms import compute_irms_db

        irms = np.abs(np.random.randn(1000))
        with self.assertRaises(NotImplementedError):
            compute_irms_db(irms)

    # TODO: Add tests when implemented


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
