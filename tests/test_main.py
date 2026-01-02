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

    def test_analyze_shock_synthetic_signal(self):
        """Test analyze_shock with synthetic shock signal."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()

        # Create synthetic shock signal with clearer noise/shock separation
        sample_rate = 102400
        duration = 0.1  # 100 ms total
        t = np.arange(0, duration, 1 / sample_rate)

        # Pre-shock noise (first 10ms) - very low amplitude
        pre_noise = np.random.randn(int(0.01 * sample_rate)) * 0.001

        # Shock pulse (damped sine, ~20ms) - high amplitude
        shock_duration = 0.02
        shock_t = np.arange(0, shock_duration, 1 / sample_rate)
        shock = 100 * np.exp(-100 * shock_t) * np.sin(2 * np.pi * 500 * shock_t)

        # Post-shock noise (remaining time) - low amplitude
        post_length = len(t) - len(pre_noise) - len(shock)
        post_noise = np.random.randn(post_length) * 0.002

        signal = np.concatenate([pre_noise, shock, post_noise])

        results = analyzer.analyze_shock(signal, sample_rate=sample_rate)

        # Verify results structure
        self.assertGreater(results.t_pre, 0)
        self.assertGreater(results.t_e, 0)
        self.assertGreater(results.t_E, 0)
        self.assertGreaterEqual(results.t_post, 0)
        self.assertGreater(results.peak_amplitude, 50)  # Should detect ~100G peak
        self.assertGreater(results.snr_db, 60)  # Should have good SNR with low noise

    def test_analyze_shock_validates_input(self):
        """Test that analyze_shock validates input parameters."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()

        # Empty signal should raise ValueError
        with self.assertRaises(ValueError):
            analyzer.analyze_shock(np.array([]), sample_rate=102400)

        # Invalid sample rate should raise ValueError
        with self.assertRaises(ValueError):
            analyzer.analyze_shock(np.random.randn(1000), sample_rate=0)

        with self.assertRaises(ValueError):
            analyzer.analyze_shock(np.random.randn(1000), sample_rate=-100)

    def test_analyze_shock_with_time_array(self):
        """Test analyze_shock accepts optional time array."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        sample_rate = 10000
        duration = 0.1  # 100 ms total
        t = np.arange(0, duration, 1 / sample_rate)

        # Pre-shock noise region (first 20ms = 20%)
        pre_samples = int(0.02 * sample_rate)
        pre_noise = np.random.randn(pre_samples) * 0.001

        # Simple decaying shock
        shock_t = np.arange(0, duration - 0.02, 1 / sample_rate)
        shock = 50 * np.exp(-100 * shock_t) * np.sin(2 * np.pi * 500 * shock_t)

        # Post-shock - pad to match time array
        post_samples = len(t) - len(pre_noise) - len(shock)
        if post_samples > 0:
            post_noise = np.random.randn(post_samples) * 0.002
            signal = np.concatenate([pre_noise, shock, post_noise])
        else:
            signal = np.concatenate([pre_noise, shock])[: len(t)]

        results = analyzer.analyze_shock(signal, sample_rate=sample_rate, time=t)

        self.assertIsNotNone(results)
        self.assertGreater(results.t_e, 0)

    def test_generate_report_json(self):
        """Test generate_report produces valid JSON."""
        import json

        from shock_pulse_analysis.main import AnalysisResults, ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        results = AnalysisResults(
            t_pre=0.01,
            t_e=0.02,
            t_E=0.01,
            t_post=0.05,
            t_pre_idx=1024,
            t_e_idx=3072,
            t_E_start_idx=1500,
            t_E_end_idx=2500,
            noise_floor_pre=0.01,
            noise_floor_post=0.015,
            peak_amplitude=100.0,
            peak_time=0.015,
            crest_factor=4.5,
            snr_db=60.0,
            validation_passed=True,
        )

        report = analyzer.generate_report(results, output_format="json")

        # Should be valid JSON string
        self.assertIsInstance(report, str)
        parsed = json.loads(report)
        self.assertIn("t_pre", parsed)
        self.assertIn("t_e", parsed)
        self.assertIn("peak_amplitude", parsed)

    def test_generate_report_dict(self):
        """Test generate_report produces dictionary."""
        from shock_pulse_analysis.main import AnalysisResults, ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        results = AnalysisResults(
            t_pre=0.01,
            t_e=0.02,
            t_E=0.01,
            t_post=0.05,
            t_pre_idx=1024,
            t_e_idx=3072,
            t_E_start_idx=1500,
            t_E_end_idx=2500,
            noise_floor_pre=0.01,
            noise_floor_post=0.015,
            peak_amplitude=100.0,
            peak_time=0.015,
            crest_factor=4.5,
            snr_db=60.0,
            validation_passed=True,
        )

        report = analyzer.generate_report(results, output_format="dict")

        self.assertIsInstance(report, dict)
        self.assertEqual(report["t_pre"], 0.01)
        self.assertEqual(report["peak_amplitude"], 100.0)

    def test_generate_report_csv(self):
        """Test generate_report produces CSV string."""
        from shock_pulse_analysis.main import AnalysisResults, ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        results = AnalysisResults(
            t_pre=0.01,
            t_e=0.02,
            t_E=0.01,
            t_post=0.05,
            t_pre_idx=1024,
            t_e_idx=3072,
            t_E_start_idx=1500,
            t_E_end_idx=2500,
            noise_floor_pre=0.01,
            noise_floor_post=0.015,
            peak_amplitude=100.0,
            peak_time=0.015,
            crest_factor=4.5,
            snr_db=60.0,
            validation_passed=True,
        )

        report = analyzer.generate_report(results, output_format="csv")

        self.assertIsInstance(report, str)
        self.assertIn("t_pre", report)
        self.assertIn("\n", report)  # Has header and values

    def test_generate_report_invalid_format(self):
        """Test generate_report raises error for invalid format."""
        from shock_pulse_analysis.main import AnalysisResults, ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        results = AnalysisResults(
            t_pre=0.01,
            t_e=0.02,
            t_E=0.01,
            t_post=0.05,
            t_pre_idx=1024,
            t_e_idx=3072,
            t_E_start_idx=1500,
            t_E_end_idx=2500,
            noise_floor_pre=0.01,
            noise_floor_post=0.015,
            peak_amplitude=100.0,
            peak_time=0.015,
            crest_factor=4.5,
            snr_db=60.0,
            validation_passed=True,
        )

        with self.assertRaises(ValueError):
            analyzer.generate_report(results, output_format="invalid")

    def test_analyze_shock_low_snr_warning(self):
        """Test that low SNR triggers validation warning."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        sample_rate = 10000
        duration = 0.1

        # Create signal with low SNR (high noise relative to signal)
        pre_samples = int(0.02 * sample_rate)
        pre_noise = np.random.randn(pre_samples) * 1.0  # High noise

        shock_t = np.arange(0, 0.03, 1 / sample_rate)
        shock = 10 * np.exp(-100 * shock_t) * np.sin(2 * np.pi * 500 * shock_t)

        post_samples = int(duration * sample_rate) - len(pre_noise) - len(shock)
        post_noise = np.random.randn(post_samples) * 1.0

        signal = np.concatenate([pre_noise, shock, post_noise])

        results = analyzer.analyze_shock(signal, sample_rate=sample_rate)

        # Should have validation message about SNR
        self.assertTrue(
            any("SNR" in msg for msg in results.validation_messages)
            or results.snr_db < 60
        )

    def test_analyze_shock_short_signal(self):
        """Test analysis with short shock region (uses simple CF)."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        sample_rate = 10000

        # Create very short signal where shock region < 100 samples
        pre_samples = 50
        pre_noise = np.random.randn(pre_samples) * 0.001

        # Very short shock (50 samples)
        shock = (
            100
            * np.exp(-np.linspace(0, 5, 50))
            * np.sin(np.linspace(0, 10 * np.pi, 50))
        )

        post_noise = np.random.randn(100) * 0.002
        signal = np.concatenate([pre_noise, shock, post_noise])

        results = analyzer.analyze_shock(signal, sample_rate=sample_rate)

        # Should still produce results
        self.assertIsNotNone(results)
        self.assertGreater(results.crest_factor, 0)


class TestPlotResults(unittest.TestCase):
    """Tests for ShockPulseAnalyzer.plot_results method."""

    def setUp(self):
        """Set up test fixtures."""
        # Use non-interactive backend
        import matplotlib

        matplotlib.use("Agg")

        np.random.seed(42)
        self.sample_rate = 10000

        # Create synthetic shock
        pre_samples = 200
        pre_noise = np.random.randn(pre_samples) * 0.01

        shock_samples = 500
        t_shock = np.linspace(0, 0.05, shock_samples)
        shock = 100 * np.exp(-50 * t_shock) * np.sin(2 * np.pi * 500 * t_shock)

        post_samples = 300
        post_noise = np.random.randn(post_samples) * 0.02

        self.signal = np.concatenate([pre_noise, shock, post_noise])

    def tearDown(self):
        """Clean up matplotlib figures."""
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_plot_results_returns_figure(self):
        """Test plot_results returns a matplotlib figure."""
        import matplotlib.pyplot as plt

        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        results = analyzer.analyze_shock(self.signal, self.sample_rate)

        fig = analyzer.plot_results(self.signal, self.sample_rate, results)
        self.assertIsInstance(fig, plt.Figure)

    def test_plot_results_has_multiple_panels(self):
        """Test plot has multiple subplots/panels."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        results = analyzer.analyze_shock(self.signal, self.sample_rate)

        fig = analyzer.plot_results(self.signal, self.sample_rate, results)
        self.assertGreaterEqual(len(fig.get_axes()), 2)

    def test_plot_results_saves_to_file(self):
        """Test plot_results saves to file when output_path provided."""
        import tempfile
        from pathlib import Path

        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()
        results = analyzer.analyze_shock(self.signal, self.sample_rate)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "results.png"
            _ = analyzer.plot_results(
                self.signal, self.sample_rate, results, output_path=str(output_path)
            )
            self.assertTrue(output_path.exists())

    def test_plot_results_with_different_signals(self):
        """Test plot_results works with various signal types."""
        from shock_pulse_analysis.main import ShockPulseAnalyzer

        analyzer = ShockPulseAnalyzer()

        # Test with longer signal
        long_signal = np.concatenate([self.signal, self.signal])
        results = analyzer.analyze_shock(long_signal, self.sample_rate)
        _ = analyzer.plot_results(long_signal, self.sample_rate, results)
        # If we get here without exception, test passes


if __name__ == "__main__":
    unittest.main()
