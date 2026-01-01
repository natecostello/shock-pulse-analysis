"""
Tests for the main module (ShockPulseAnalyzer and related classes).
"""

import unittest

import numpy as np


class TestAnalysisConfig(unittest.TestCase):
    """Tests for AnalysisConfig dataclass."""

    def test_default_values(self):
        """Test AnalysisConfig has correct default values."""
        from shock_pulse_analysis.main import AnalysisConfig

        config = AnalysisConfig()

        self.assertEqual(config.noise_floor_method, "rms")
        self.assertEqual(config.threshold_multiplier, 4.0)
        self.assertEqual(config.crest_factor_default, 3.0)
        self.assertEqual(config.decay_db, -20.0)
        self.assertEqual(config.num_cf_intervals, 10)
        self.assertTrue(config.require_velocity_validation)

    def test_custom_values(self):
        """Test AnalysisConfig with custom values."""
        from shock_pulse_analysis.main import AnalysisConfig

        config = AnalysisConfig(
            noise_floor_method="std",
            threshold_multiplier=5.0,
            crest_factor_default=4.0,
            decay_db=-40.0,
            num_cf_intervals=20,
            require_velocity_validation=False,
        )

        self.assertEqual(config.noise_floor_method, "std")
        self.assertEqual(config.threshold_multiplier, 5.0)
        self.assertEqual(config.crest_factor_default, 4.0)
        self.assertEqual(config.decay_db, -40.0)
        self.assertEqual(config.num_cf_intervals, 20)
        self.assertFalse(config.require_velocity_validation)


class TestAnalysisResults(unittest.TestCase):
    """Tests for AnalysisResults dataclass."""

    def test_create_results(self):
        """Test creating AnalysisResults instance."""
        from shock_pulse_analysis.main import AnalysisResults

        results = AnalysisResults(
            t_pre=0.1,
            t_e=0.05,
            t_E=0.02,
            t_post=0.5,
            t_pre_idx=10000,
            t_e_idx=15000,
            t_E_start_idx=10500,
            t_E_end_idx=12500,
            noise_floor_pre=0.001,
            noise_floor_post=0.002,
            peak_amplitude=100.0,
            peak_time=0.11,
            crest_factor=5.0,
            snr_db=65.0,
            validation_passed=True,
        )

        self.assertEqual(results.t_pre, 0.1)
        self.assertEqual(results.t_e, 0.05)
        self.assertEqual(results.t_E, 0.02)
        self.assertEqual(results.t_post, 0.5)
        self.assertTrue(results.validation_passed)
        self.assertEqual(results.validation_messages, [])
        self.assertEqual(results.metadata, {})


class TestShockPulseAnalyzer(unittest.TestCase):
    """Tests for ShockPulseAnalyzer class."""

    def test_init_default_config(self):
        """Test analyzer initialization with default config."""
        from shock_pulse_analysis.main import AnalysisConfig, ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()

        self.assertIsInstance(analyzer.config, AnalysisConfig)
        self.assertEqual(analyzer.config.noise_floor_method, "rms")

    def test_init_custom_config(self):
        """Test analyzer initialization with custom config."""
        from shock_pulse_analysis.main import AnalysisConfig, ShockPulseAnalyzer

        config = AnalysisConfig(threshold_multiplier=6.0)
        analyzer = ShockPulseAnalyzer(config=config)

        self.assertEqual(analyzer.config.threshold_multiplier, 6.0)

    def test_analyze_shock_not_implemented(self):
        """Test analyze_shock raises NotImplementedError."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        signal = np.random.randn(10000)

        with self.assertRaises(NotImplementedError):
            analyzer.analyze_shock(signal, sample_rate=102400)

    def test_generate_report_not_implemented(self):
        """Test generate_report raises NotImplementedError."""
        from shock_pulse_analysis.main import AnalysisResults, ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        # Create minimal results for testing
        results = AnalysisResults(
            t_pre=0.1,
            t_e=0.05,
            t_E=0.02,
            t_post=0.5,
            t_pre_idx=10000,
            t_e_idx=15000,
            t_E_start_idx=10500,
            t_E_end_idx=12500,
            noise_floor_pre=0.001,
            noise_floor_post=0.002,
            peak_amplitude=100.0,
            peak_time=0.11,
            crest_factor=5.0,
            snr_db=65.0,
            validation_passed=True,
        )

        with self.assertRaises(NotImplementedError):
            analyzer.generate_report(results)

    def test_plot_results_not_implemented(self):
        """Test plot_results raises NotImplementedError."""
        from shock_pulse_analysis.main import AnalysisResults, ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        signal = np.random.randn(10000)
        results = AnalysisResults(
            t_pre=0.1,
            t_e=0.05,
            t_E=0.02,
            t_post=0.5,
            t_pre_idx=10000,
            t_e_idx=15000,
            t_E_start_idx=10500,
            t_E_end_idx=12500,
            noise_floor_pre=0.001,
            noise_floor_post=0.002,
            peak_amplitude=100.0,
            peak_time=0.11,
            crest_factor=5.0,
            snr_db=65.0,
            validation_passed=True,
        )

        with self.assertRaises(NotImplementedError):
            analyzer.plot_results(signal, 102400, results)


if __name__ == "__main__":
    unittest.main()
