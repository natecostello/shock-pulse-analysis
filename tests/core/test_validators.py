"""
Tests for signal validation module.
"""

import unittest

import numpy as np


class TestValidationResult(unittest.TestCase):
    """Tests for ValidationResult dataclass."""

    def test_create_result(self):
        """Test creating ValidationResult instance."""
        from shock_pulse_analysis.core.validators import ValidationResult

        result = ValidationResult(
            passed=True,
            message="Validation passed",
            details={"metric": 0.5},
        )

        self.assertTrue(result.passed)
        self.assertEqual(result.message, "Validation passed")
        self.assertEqual(result.details["metric"], 0.5)


class TestValidateSignalProperties(unittest.TestCase):
    """Tests for validate_signal_properties function."""

    def test_clean_signal_passes_validation(self):
        """Test that a clean signal passes all validation checks."""
        from shock_pulse_analysis.core.validators import validate_signal_properties

        # Create a clean signal: 1 second at 10 kHz sample rate
        # max_freq=2000 Hz requires sample_rate >= 5000 Hz (2.5x)
        sample_rate = 10000.0
        duration = 1.0
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Clean signal: sum of sinusoids within bandwidth
        signal = 0.5 * np.sin(2 * np.pi * 100 * t) + 0.3 * np.sin(2 * np.pi * 500 * t)

        result = validate_signal_properties(signal, sample_rate, max_freq=2000.0)

        self.assertTrue(result.passed)
        self.assertIn("passed", result.message.lower())
        self.assertIn("has_nan", result.details)
        self.assertFalse(result.details["has_nan"])

    def test_signal_with_nan_fails_validation(self):
        """Test that signal with NaN values fails validation."""
        from shock_pulse_analysis.core.validators import validate_signal_properties

        signal = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        result = validate_signal_properties(signal, sample_rate=1000.0)

        self.assertFalse(result.passed)
        self.assertTrue(result.details["has_nan"])
        self.assertIn("nan", result.message.lower())

    def test_signal_with_inf_fails_validation(self):
        """Test that signal with Inf values fails validation."""
        from shock_pulse_analysis.core.validators import validate_signal_properties

        signal = np.array([1.0, 2.0, np.inf, 4.0, 5.0])
        result = validate_signal_properties(signal, sample_rate=1000.0)

        self.assertFalse(result.passed)
        self.assertTrue(result.details["has_inf"])
        self.assertIn("inf", result.message.lower())

    def test_clipped_signal_detected(self):
        """Test detection of clipped signal (repeated max/min values)."""
        from shock_pulse_analysis.core.validators import validate_signal_properties

        # Create a signal that clips at ±10
        t = np.linspace(0, 1, 10000)
        signal = 15 * np.sin(2 * np.pi * 10 * t)
        signal = np.clip(signal, -10, 10)

        result = validate_signal_properties(signal, sample_rate=10000.0)

        self.assertFalse(result.passed)
        self.assertTrue(result.details["has_clipping"])
        self.assertIn("clip", result.message.lower())

    def test_inadequate_sample_rate_detected(self):
        """Test detection of inadequate sample rate for max frequency."""
        from shock_pulse_analysis.core.validators import validate_signal_properties

        # sample_rate=1000 Hz is inadequate for max_freq=1000 Hz
        # (need >= 2.5 * 1000 = 2500 Hz per MIL-STD)
        signal = np.random.randn(1000)
        result = validate_signal_properties(
            signal, sample_rate=1000.0, max_freq=1000.0
        )

        self.assertFalse(result.passed)
        self.assertIn("sample_rate_adequate", result.details)
        self.assertFalse(result.details["sample_rate_adequate"])
        self.assertIn("sample rate", result.message.lower())

    def test_empty_signal_raises_error(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.core.validators import validate_signal_properties

        signal = np.array([])
        with self.assertRaises(ValueError) as context:
            validate_signal_properties(signal, sample_rate=1000.0)
        self.assertIn("empty", str(context.exception).lower())


class TestValidateVelocityIntegration(unittest.TestCase):
    """Tests for validate_velocity_integration function."""

    def test_not_implemented(self):
        """Test validate_velocity_integration raises NotImplementedError."""
        from shock_pulse_analysis.core.validators import validate_velocity_integration

        acceleration = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            validate_velocity_integration(acceleration, sample_rate=102400)

    # TODO: Add tests when implemented


class TestValidateDisplacementIntegration(unittest.TestCase):
    """Tests for validate_displacement_integration function."""

    def test_not_implemented(self):
        """Test validate_displacement_integration raises NotImplementedError."""
        from shock_pulse_analysis.core.validators import (
            validate_displacement_integration,
        )

        velocity = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            validate_displacement_integration(velocity, sample_rate=102400)

    # TODO: Add tests when implemented


class TestDetectSignalAnomalies(unittest.TestCase):
    """Tests for detect_signal_anomalies function."""

    def test_not_implemented(self):
        """Test detect_signal_anomalies raises NotImplementedError."""
        from shock_pulse_analysis.core.validators import detect_signal_anomalies

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            detect_signal_anomalies(signal, noise_floor_level=0.01)

    # TODO: Add tests when implemented


class TestValidateShockSimple(unittest.TestCase):
    """Tests for validate_shock_simple function."""

    def test_not_implemented(self):
        """Test validate_shock_simple raises NotImplementedError."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        signal = np.random.randn(1000)
        with self.assertRaises(NotImplementedError):
            validate_shock_simple(signal, sample_rate=102400)

    # TODO: Add tests when implemented


if __name__ == "__main__":
    unittest.main()
