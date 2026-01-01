"""
Example script demonstrating basic shock pulse analysis.

This script shows how to use the shock_pulse_analysis package to analyze
a synthetic shock pulse signal.
"""

import numpy as np

# Note: These imports will work once the package is fully implemented
# from shock_pulse_analysis import ShockPulseAnalyzer
# from shock_pulse_analysis.core import compute_instantaneous_rms, compute_all_intervals
# from shock_pulse_analysis.utils import plot_all_intervals


def generate_synthetic_shock(
    duration: float = 0.8,
    sample_rate: float = 102400,
    t_pre: float = 0.1,
    t_e: float = 0.05,
    peak_amplitude: float = 100.0,
    noise_level: float = 0.1,
) -> tuple:
    """Generate a synthetic shock pulse for demonstration.

    Args:
        duration: Total signal duration in seconds.
        sample_rate: Sample rate in Hz.
        t_pre: Pre-shock duration in seconds.
        t_e: Shock duration in seconds.
        peak_amplitude: Peak amplitude in G.
        noise_level: RMS noise level in G.

    Returns:
        Tuple of (time_array, signal_array).
    """
    n_samples = int(duration * sample_rate)
    time = np.linspace(0, duration, n_samples)

    # Start with noise floor
    signal = np.random.randn(n_samples) * noise_level

    # Add shock pulse (half-sine approximation)
    shock_start_idx = int(t_pre * sample_rate)
    shock_end_idx = shock_start_idx + int(t_e * sample_rate)
    shock_samples = shock_end_idx - shock_start_idx

    # Half-sine pulse
    t_shock = np.linspace(0, np.pi, shock_samples)
    shock_pulse = peak_amplitude * np.sin(t_shock)

    # Apply exponential decay to post-peak region
    peak_idx = shock_samples // 2
    decay = np.ones(shock_samples)
    decay[peak_idx:] = np.exp(-5 * np.linspace(0, 1, shock_samples - peak_idx))
    shock_pulse *= decay

    signal[shock_start_idx:shock_end_idx] += shock_pulse

    return time, signal


def main():
    """Main demonstration function."""
    print("Shock Pulse Analysis - Example Script")
    print("=" * 50)

    # Generate synthetic shock
    print("\nGenerating synthetic shock pulse...")
    time, signal = generate_synthetic_shock(
        duration=0.8,
        sample_rate=102400,
        t_pre=0.1,
        t_e=0.05,
        peak_amplitude=100.0,
        noise_level=0.1,
    )

    print(f"  Signal length: {len(signal)} samples")
    print(f"  Duration: {time[-1]:.3f} s")
    print(f"  Peak amplitude: {np.max(np.abs(signal)):.2f} G")
    print(f"  RMS level: {np.sqrt(np.mean(signal**2)):.2f} G")

    # TODO: Once implemented, use the analyzer
    # print("\nAnalyzing shock pulse...")
    # analyzer = ShockPulseAnalyzer()
    # results = analyzer.analyze_shock(signal, sample_rate=102400)
    #
    # print(f"\nResults:")
    # print(f"  T_pre: {results.t_pre:.4f} s")
    # print(f"  T_e: {results.t_e:.4f} s")
    # print(f"  T_E: {results.t_E:.4f} s")
    # print(f"  T_post: {results.t_post:.4f} s")
    # print(f"  Crest factor: {results.crest_factor:.2f}")
    # print(f"  SNR: {results.snr_db:.1f} dB")

    print("\n[Package implementation in progress - full analysis coming soon]")


if __name__ == "__main__":
    main()
