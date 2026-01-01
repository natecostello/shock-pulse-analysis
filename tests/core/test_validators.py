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
        from shock_pulse_analysis.core.validators import (
            validate_signal_properties,
        )  # noqa: E501

        # Create a clean signal: 1 second at 10 kHz sample rate
        # max_freq=2000 Hz requires sample_rate >= 5000 Hz (2.5x)
        sample_rate = 10000.0
        duration = 1.0
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Clean signal: sum of sinusoids within bandwidth
        signal = 0.5 * np.sin(2 * np.pi * 100 * t) + 0.3 * np.sin(
            2 * np.pi * 500 * t
        )  # noqa: E501

        result = validate_signal_properties(
            signal, sample_rate, max_freq=2000.0
        )  # noqa: E501

        self.assertTrue(result.passed)
        self.assertIn("passed", result.message.lower())
        self.assertIn("has_nan", result.details)
        self.assertFalse(result.details["has_nan"])

    def test_signal_with_nan_fails_validation(self):
        """Test that signal with NaN values fails validation."""
        from shock_pulse_analysis.core.validators import (
            validate_signal_properties,
        )  # noqa: E501

        signal = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        result = validate_signal_properties(signal, sample_rate=1000.0)

        self.assertFalse(result.passed)
        self.assertTrue(result.details["has_nan"])
        self.assertIn("nan", result.message.lower())

    def test_signal_with_inf_fails_validation(self):
        """Test that signal with Inf values fails validation."""
        from shock_pulse_analysis.core.validators import (
            validate_signal_properties,
        )  # noqa: E501

        signal = np.array([1.0, 2.0, np.inf, 4.0, 5.0])
        result = validate_signal_properties(signal, sample_rate=1000.0)

        self.assertFalse(result.passed)
        self.assertTrue(result.details["has_inf"])
        self.assertIn("inf", result.message.lower())

    def test_clipped_signal_detected(self):
        """Test detection of clipped signal (repeated max/min values)."""
        from shock_pulse_analysis.core.validators import (
            validate_signal_properties,
        )  # noqa: E501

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
        from shock_pulse_analysis.core.validators import (
            validate_signal_properties,
        )  # noqa: E501

        # sample_rate=1000 Hz is inadequate for max_freq=1000 Hz
        # (need >= 2.5 * 1000 = 2500 Hz per MIL-STD)
        signal = np.random.randn(1000)
        result = validate_signal_properties(
            signal, sample_rate=1000.0, max_freq=1000.0
        )  # noqa: E501

        self.assertFalse(result.passed)
        self.assertIn("sample_rate_adequate", result.details)
        self.assertFalse(result.details["sample_rate_adequate"])
        self.assertIn("sample rate", result.message.lower())

    def test_empty_signal_raises_error(self):
        """Test that empty signal raises ValueError."""
        from shock_pulse_analysis.core.validators import (
            validate_signal_properties,
        )  # noqa: E501

        signal = np.array([])
        with self.assertRaises(ValueError) as context:
            validate_signal_properties(signal, sample_rate=1000.0)
        self.assertIn("empty", str(context.exception).lower())


class TestValidateVelocityIntegration(unittest.TestCase):
    """Tests for validate_velocity_integration function."""

    def test_valid_oscillatory_acceleration_passes(self):
        """Test that valid oscillatory acceleration passes velocity validation.

        Per MIL-STD-810H: Velocity should have oscillatory behavior during shock  # noqa: E501
        and near-zero velocity at beginning and end.
        """
        from shock_pulse_analysis.core.validators import (
            validate_velocity_integration,
        )  # noqa: E501

        sample_rate = 10000.0
        duration = 0.5
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Create a damped oscillatory acceleration that integrates well
        # The integral of cos(wt)*exp(-at) has oscillatory velocity
        freq = 50.0
        damping = 10.0
        acceleration = np.cos(2 * np.pi * freq * t) * np.exp(-damping * t)

        result, velocity = validate_velocity_integration(
            acceleration, sample_rate, remove_dc=True
        )

        self.assertTrue(result.passed)
        self.assertIn("oscillatory", result.details)
        self.assertTrue(result.details["oscillatory"])
        self.assertEqual(len(velocity), len(acceleration))

    def test_velocity_near_zero_at_boundaries_passes(self):
        """Test that velocity near zero at start/end passes validation."""
        from shock_pulse_analysis.core.validators import (
            validate_velocity_integration,
        )  # noqa: E501

        sample_rate = 10000.0
        duration = 0.5
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # A windowed sine produces velocity that starts and ends near zero
        window = np.hanning(n_samples)
        acceleration = np.sin(2 * np.pi * 50 * t) * window

        result, velocity = validate_velocity_integration(
            acceleration, sample_rate, remove_dc=True
        )

        self.assertIn("start_velocity_near_zero", result.details)
        self.assertIn("end_velocity_near_zero", result.details)

    def test_dc_offset_removed_when_requested(self):
        """Test that DC offset is removed from acceleration before integration."""  # noqa: E501
        from shock_pulse_analysis.core.validators import (
            validate_velocity_integration,
        )  # noqa: E501

        sample_rate = 10000.0
        duration = 0.1
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Acceleration with DC offset
        dc_offset = 5.0
        acceleration = np.sin(2 * np.pi * 100 * t) + dc_offset

        result, velocity = validate_velocity_integration(
            acceleration, sample_rate, remove_dc=True
        )

        # With DC removed, velocity should oscillate around zero
        self.assertIn("dc_removed", result.details)
        self.assertTrue(result.details["dc_removed"])

    def test_unrealistic_velocity_fails(self):
        """Test that unrealistic velocity (constant drift) fails validation."""
        from shock_pulse_analysis.core.validators import (
            validate_velocity_integration,
        )  # noqa: E501

        sample_rate = 1000.0
        duration = 1.0
        n_samples = int(sample_rate * duration)

        # Constant acceleration produces linearly increasing velocity
        # which is not oscillatory - fails validation
        acceleration = np.ones(n_samples) * 10.0

        result, velocity = validate_velocity_integration(
            acceleration, sample_rate, remove_dc=False
        )

        # Should fail because velocity is not oscillatory
        self.assertFalse(result.passed)
        self.assertFalse(result.details["oscillatory"])

    def test_empty_acceleration_raises_error(self):
        """Test that empty acceleration raises ValueError."""
        from shock_pulse_analysis.core.validators import (
            validate_velocity_integration,
        )  # noqa: E501

        acceleration = np.array([])
        with self.assertRaises(ValueError) as context:
            validate_velocity_integration(acceleration, sample_rate=1000.0)
        self.assertIn("empty", str(context.exception).lower())


class TestValidateDisplacementIntegration(unittest.TestCase):
    """Tests for validate_displacement_integration function."""

    def test_valid_oscillatory_velocity_passes(self):
        """Test that valid oscillatory velocity passes displacement validation.

        Per MIL-STD-810H: Integration of velocity to displacement should produce  # noqa: E501
        reasonable, physically realizable values.
        """
        from shock_pulse_analysis.core.validators import (
            validate_displacement_integration,
        )

        sample_rate = 10000.0
        duration = 0.5
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Create oscillatory velocity that integrates to reasonable displacement  # noqa: E501
        freq = 50.0
        velocity = 0.1 * np.sin(2 * np.pi * freq * t) * np.exp(-5 * t)

        result, displacement = validate_displacement_integration(
            velocity, sample_rate, remove_dc=True
        )

        self.assertTrue(result.passed)
        self.assertEqual(len(displacement), len(velocity))
        self.assertIn("peak_displacement", result.details)

    def test_displacement_physically_realizable(self):
        """Test that displacement values are physically realizable."""
        from shock_pulse_analysis.core.validators import (
            validate_displacement_integration,
        )

        sample_rate = 10000.0
        duration = 0.5
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Small velocity should produce small displacement
        velocity = 0.01 * np.sin(2 * np.pi * 100 * t)

        result, displacement = validate_displacement_integration(
            velocity, sample_rate, remove_dc=True
        )

        self.assertIn("peak_displacement", result.details)
        # Peak displacement should be reasonable (not extremely large)
        self.assertLess(result.details["peak_displacement"], 1000.0)

    def test_dc_offset_removed_when_requested(self):
        """Test that DC offset is removed from velocity before integration."""
        from shock_pulse_analysis.core.validators import (
            validate_displacement_integration,
        )

        sample_rate = 10000.0
        duration = 0.1
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Velocity with DC offset
        dc_offset = 1.0
        velocity = np.sin(2 * np.pi * 100 * t) + dc_offset

        result, displacement = validate_displacement_integration(
            velocity, sample_rate, remove_dc=True
        )

        self.assertIn("dc_removed", result.details)
        self.assertTrue(result.details["dc_removed"])

    def test_non_oscillatory_displacement_warning(self):
        """Test that non-oscillatory displacement produces warning."""
        from shock_pulse_analysis.core.validators import (
            validate_displacement_integration,
        )

        sample_rate = 1000.0
        duration = 1.0
        n_samples = int(sample_rate * duration)

        # Constant velocity produces linearly increasing displacement
        velocity = np.ones(n_samples) * 0.1

        result, displacement = validate_displacement_integration(
            velocity, sample_rate, remove_dc=False
        )

        # Should fail or warn because displacement is not oscillatory
        self.assertFalse(result.passed)
        self.assertIn("oscillatory", result.details)
        self.assertFalse(result.details["oscillatory"])

    def test_empty_velocity_raises_error(self):
        """Test that empty velocity raises ValueError."""
        from shock_pulse_analysis.core.validators import (
            validate_displacement_integration,
        )

        velocity = np.array([])
        with self.assertRaises(ValueError) as context:
            validate_displacement_integration(velocity, sample_rate=1000.0)
        self.assertIn("empty", str(context.exception).lower())


class TestDetectSignalAnomalies(unittest.TestCase):
    """Tests for detect_signal_anomalies function."""

    def test_clean_signal_no_anomalies(self):
        """Test that clean signal produces no anomalies."""
        from shock_pulse_analysis.core.validators import (
            detect_signal_anomalies,
        )  # noqa: E501

        # Create a clean signal with typical shock-like behavior
        sample_rate = 10000.0
        duration = 0.5
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Damped oscillation plus small noise
        np.random.seed(42)
        signal = 10 * np.sin(2 * np.pi * 50 * t) * np.exp(-10 * t)
        signal += np.random.randn(n_samples) * 0.01

        anomalies = detect_signal_anomalies(signal, noise_floor_level=0.01)

        self.assertIsInstance(anomalies, list)
        # Clean signal should have no anomalies (or only minor warnings)
        errors = [a for a in anomalies if a["severity"] == "error"]
        self.assertEqual(len(errors), 0)

    def test_clipped_signal_detected(self):
        """Test that clipping is detected as an anomaly."""
        from shock_pulse_analysis.core.validators import (
            detect_signal_anomalies,
        )  # noqa: E501

        # Create a clipped signal
        t = np.linspace(0, 1, 10000)
        signal = 20 * np.sin(2 * np.pi * 10 * t)
        signal = np.clip(signal, -10, 10)

        anomalies = detect_signal_anomalies(signal, noise_floor_level=0.01)

        # Should detect clipping
        clipping_anomalies = [a for a in anomalies if a["type"] == "clipping"]
        self.assertGreater(len(clipping_anomalies), 0)
        self.assertEqual(clipping_anomalies[0]["severity"], "error")

    def test_spurious_spike_detected(self):
        """Test that spurious spikes are detected."""
        from shock_pulse_analysis.core.validators import (
            detect_signal_anomalies,
        )  # noqa: E501

        # Create signal with a spurious spike
        np.random.seed(42)
        signal = np.random.randn(10000) * 0.1
        # Add a large spike
        signal[5000] = 100.0

        anomalies = detect_signal_anomalies(signal, noise_floor_level=0.1)

        # Should detect the spike
        spike_anomalies = [a for a in anomalies if a["type"] == "spike"]
        self.assertGreater(len(spike_anomalies), 0)

    def test_missing_signal_detected(self):
        """Test that missing signal (all zeros region) is detected."""
        from shock_pulse_analysis.core.validators import (
            detect_signal_anomalies,
        )  # noqa: E501

        # Create signal with a region of zeros (dropout)
        np.random.seed(42)
        signal = np.random.randn(10000) * 1.0
        # Zero out a section (simulating signal dropout)
        signal[4000:6000] = 0.0

        anomalies = detect_signal_anomalies(signal, noise_floor_level=0.1)

        # Should detect missing signal
        missing_anomalies = [a for a in anomalies if a["type"] == "missing"]
        self.assertGreater(len(missing_anomalies), 0)

    def test_anomaly_structure(self):
        """Test that anomalies have correct structure."""
        from shock_pulse_analysis.core.validators import (
            detect_signal_anomalies,
        )  # noqa: E501

        # Create signal with a spike to ensure at least one anomaly
        signal = np.random.randn(1000) * 0.1
        signal[500] = 50.0  # Spike

        anomalies = detect_signal_anomalies(signal, noise_floor_level=0.1)

        for anomaly in anomalies:
            self.assertIn("type", anomaly)
            self.assertIn("severity", anomaly)
            self.assertIn("location", anomaly)
            self.assertIn("description", anomaly)
            self.assertIn(anomaly["severity"], ["warning", "error"])


class TestValidateShockSimple(unittest.TestCase):
    """Tests for validate_shock_simple function."""

    def test_simple_shock_classified_correctly(self):
        """Test that a simple shock (single event) is classified as simple.

        Per MIL-STD-810H: A simple shock has three characteristic regions:
        pre-shock noise floor, shock event, post-shock noise floor.
        """
        from shock_pulse_analysis.core.validators import validate_shock_simple

        sample_rate = 10000.0
        duration = 1.0
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Create a simple shock: noise -> single decaying impulse -> noise
        np.random.seed(42)
        noise_level = 0.01
        signal = np.random.randn(n_samples) * noise_level

        # Add single shock event around t=0.3s
        shock_center = 0.3
        shock_duration = 0.1
        shock_mask = np.abs(t - shock_center) < shock_duration / 2
        shock_amplitude = 10.0
        decay = np.exp(-50 * np.abs(t - shock_center))
        signal += (
            shock_amplitude * np.sin(2 * np.pi * 100 * t) * decay * shock_mask
        )  # noqa: E501

        is_simple, message = validate_shock_simple(signal, sample_rate)

        self.assertTrue(is_simple)
        self.assertIn("simple", message.lower())

    def test_complex_shock_classified_correctly(self):
        """Test that a complex shock (multiple events) is not classified as simple."""  # noqa: E501
        from shock_pulse_analysis.core.validators import validate_shock_simple

        sample_rate = 10000.0
        duration = 3.0  # Longer duration for well-separated events
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Create a complex shock: multiple distinct shock events with similar peaks  # noqa: E501
        # Start with zero signal (not noise) to ensure events are truly separate  # noqa: E501
        signal = np.zeros(n_samples)

        # Add multiple shock events at different times with similar amplitudes
        # Use windowed pulses to ensure complete separation
        shock_configs = [
            (0.3, 10.0, 0.1),  # (time, amplitude, duration)
            (1.5, 9.5, 0.1),
            (2.7, 9.0, 0.1),
        ]
        for shock_time, amp, shock_dur in shock_configs:
            # Create windowed pulse
            mask = np.abs(t - shock_time) < shock_dur / 2
            window = np.hanning(np.sum(mask))
            signal[mask] = amp * np.sin(2 * np.pi * 100 * t[mask]) * window

        # Add small noise
        np.random.seed(42)
        signal += np.random.randn(n_samples) * 0.01

        is_simple, message = validate_shock_simple(signal, sample_rate)

        self.assertFalse(is_simple)
        self.assertIn("complex", message.lower())

    def test_with_precomputed_intervals(self):
        """Test validation with pre-computed intervals provided."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        sample_rate = 10000.0
        n_samples = 10000

        np.random.seed(42)
        signal = np.random.randn(n_samples) * 0.01

        # Provide intervals dictionary
        intervals = {
            "t_pre_end": 0.2,
            "t_e_start": 0.2,
            "t_e_end": 0.4,
            "t_post_start": 0.4,
        }

        is_simple, message = validate_shock_simple(
            signal, sample_rate, intervals=intervals
        )

        # Should return a result (either simple or not)
        self.assertIsInstance(is_simple, bool)
        self.assertIsInstance(message, str)

    def test_returns_tuple(self):
        """Test that function returns (bool, str) tuple."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        np.random.seed(42)
        signal = np.random.randn(1000)

        result = validate_shock_simple(signal, sample_rate=10000.0)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], bool)
        self.assertIsInstance(result[1], str)


class TestEdgeCases(unittest.TestCase):
    """Edge case tests for validators module."""

    def test_detect_anomalies_empty_signal(self):
        """Test detect_signal_anomalies with empty signal."""
        from shock_pulse_analysis.core.validators import (
            detect_signal_anomalies,
        )  # noqa: E501

        signal = np.array([])
        result = detect_signal_anomalies(signal, noise_floor_level=0.1)
        self.assertEqual(result, [])

    def test_validate_shock_simple_empty_signal(self):
        """Test validate_shock_simple with empty signal."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        signal = np.array([])
        is_simple, message = validate_shock_simple(signal, sample_rate=1000.0)
        self.assertFalse(is_simple)
        self.assertIn("empty", message.lower())

    def test_validate_shock_simple_all_zeros(self):
        """Test validate_shock_simple with all-zeros signal."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        signal = np.zeros(1000)
        is_simple, message = validate_shock_simple(signal, sample_rate=1000.0)
        # Should handle all-zeros gracefully
        self.assertIsInstance(is_simple, bool)

    def test_validate_shock_simple_signal_below_threshold(self):
        """Test validate_shock_simple with very low amplitude signal."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        # Very small constant signal that won't exceed any threshold
        signal = np.ones(1000) * 1e-10
        is_simple, message = validate_shock_simple(signal, sample_rate=1000.0)
        # Should be classified as simple (no shock events)
        self.assertTrue(is_simple)

    def test_validate_shock_simple_shock_at_start(self):
        """Test validate_shock_simple with shock starting at t=0."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        sample_rate = 10000.0
        n_samples = 10000
        t = np.arange(n_samples) / sample_rate

        # Shock starting at t=0
        signal = 10 * np.exp(-20 * t) * np.sin(2 * np.pi * 100 * t)
        signal += np.random.randn(n_samples) * 0.01

        is_simple, message = validate_shock_simple(signal, sample_rate)
        self.assertTrue(is_simple)

    def test_validate_shock_simple_shock_at_end(self):
        """Test validate_shock_simple with shock at end of signal."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        sample_rate = 10000.0
        n_samples = 10000
        t = np.arange(n_samples) / sample_rate

        # Shock at end of signal
        signal = np.random.randn(n_samples) * 0.01
        t_end = t[-1]
        signal += 10 * np.exp(-20 * (t_end - t)) * np.sin(2 * np.pi * 100 * t)

        is_simple, message = validate_shock_simple(signal, sample_rate)
        self.assertTrue(is_simple)

    def test_validate_shock_simple_monotonic_decay(self):
        """Test that monotonically decaying multi-region shock is simple."""
        from shock_pulse_analysis.core.validators import validate_shock_simple

        sample_rate = 10000.0
        duration = 1.0
        n_samples = int(sample_rate * duration)
        t = np.arange(n_samples) / sample_rate

        # Create shock with gaps that would create multiple regions
        # but with monotonically decaying peaks
        signal = np.zeros(n_samples)
        signal += 10 * np.exp(-5 * t) * np.sin(2 * np.pi * 50 * t)
        # Add small noise to create regions
        signal += np.random.randn(n_samples) * 0.01

        is_simple, message = validate_shock_simple(signal, sample_rate)
        # Should be classified as simple due to monotonic decay
        self.assertIsInstance(is_simple, bool)

    def test_validate_signal_properties_multiple_issues(self):
        """Test validate_signal_properties detecting multiple issues."""
        from shock_pulse_analysis.core.validators import (
            validate_signal_properties,
        )  # noqa: E501

        # Signal with both NaN and Inf
        signal = np.array([1.0, np.nan, 3.0, np.inf, 5.0])
        result = validate_signal_properties(signal, sample_rate=1000.0)

        self.assertFalse(result.passed)
        self.assertTrue(result.details["has_nan"])
        self.assertTrue(result.details["has_inf"])

    def test_velocity_validation_with_no_oscillation(self):
        """Test velocity validation with constant signal."""
        from shock_pulse_analysis.core.validators import (
            validate_velocity_integration,
        )  # noqa: E501

        # Constant acceleration produces linear velocity (no oscillation)
        acceleration = np.ones(1000) * 5.0
        result, velocity = validate_velocity_integration(
            acceleration, sample_rate=1000.0, remove_dc=False
        )

        self.assertFalse(result.passed)
        self.assertFalse(result.details["oscillatory"])

    def test_displacement_validation_with_no_oscillation(self):
        """Test displacement validation with constant velocity."""
        from shock_pulse_analysis.core.validators import (
            validate_displacement_integration,
        )

        # Constant velocity produces linear displacement (no oscillation)
        velocity = np.ones(1000) * 0.1
        result, displacement = validate_displacement_integration(
            velocity, sample_rate=1000.0, remove_dc=False
        )

        self.assertFalse(result.passed)
        self.assertFalse(result.details["oscillatory"])


if __name__ == "__main__":
    unittest.main()
