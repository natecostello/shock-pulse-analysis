"""Plot the test shock signal used in noise floor tests."""

import numpy as np
import matplotlib.pyplot as plt

# Generate realistic test signal: noise is ALWAYS present, shock ADDS to it
np.random.seed(42)
noise_amplitude = 0.5
n_samples = 7000
sample_rate = 10000.0

# Continuous measurement system noise throughout entire signal
noise = np.random.randn(n_samples) * noise_amplitude

# Shock pulse that adds to noise (starts at sample 5000)
shock_start = 5000
t_shock = np.arange(n_samples - shock_start) / sample_rate
shock = np.zeros(n_samples)
shock[shock_start:] = 100.0 * np.sin(2 * np.pi * 50 * t_shock) * np.exp(-30 * t_shock)

# Signal = noise + shock (noise is always present!)
signal = noise + shock
time = np.arange(n_samples) / sample_rate

fig, axes = plt.subplots(4, 1, figsize=(12, 10))

# Full signal
axes[0].plot(time, signal, "b-", linewidth=0.5)
axes[0].axvline(x=shock_start / sample_rate, color="r", linestyle="--", label="Shock start")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")
axes[0].set_title("Full Test Signal: signal = noise + shock")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Just the noise component
axes[1].plot(time, noise, "g-", linewidth=0.5)
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Amplitude")
axes[1].set_title(f"Noise Component (constant throughout, RMS={np.sqrt(np.mean(noise**2)):.3f})")
axes[1].grid(True, alpha=0.3)

# Just the shock component
axes[2].plot(time, shock, "r-", linewidth=0.5)
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Amplitude")
axes[2].set_title(f"Shock Component (Peak={np.max(np.abs(shock)):.1f})")
axes[2].grid(True, alpha=0.3)

# Zoom on shock region showing noise still present
axes[3].plot(time[shock_start:shock_start + 500], signal[shock_start:shock_start + 500], "b-", linewidth=0.5)
axes[3].set_xlabel("Time (s)")
axes[3].set_ylabel("Amplitude")
axes[3].set_title("Zoom: Shock region (notice noise riding on shock)")
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("test_shock_signal.png", dpi=150)
print("Plot saved to test_shock_signal.png")
plt.show()
