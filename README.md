# shock-pulse-analysis

A Python package for determining time domain features related to shock pulses as described in MIL-STD-810H Change 1, Method 516.8 Annex A and B.

## Overview

This package provides tools for identifying key temporal features from shock pulse time series data:

- **Measurement system noise floor** - Detection and characterization of the instrumentation noise floor
- **$T_{pre}$** - The time interval preceding the shock pulse  
- **$T_{e}$** - The shock duration (zero-crossing based per MIL-STD-810H)
- **$T_{E}$** - The interval within the shock duration with the highest concentration of energy
- **$T_{post}$** - The time from termination of the shock until the measurement signal approaches noise floor levels

## Installation

```bash
# Clone the repository
git clone https://github.com/username/shock-pulse-analysis.git
cd shock-pulse-analysis

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from shock_pulse_analysis import analyze_shock, plot_shock_analysis

# Load your shock data
time = np.linspace(-0.05, 1.0, 21000)  # Example: -50ms to 1s at 20 kHz
acceleration = ...  # Your acceleration data in G

# Run complete analysis
results = analyze_shock(acceleration, time)

# Access results
print(f"T_pre: {results['t_pre'][0]:.3f} to {results['t_pre'][1]:.3f} s")
print(f"T_e: {results['t_e'][0]:.3f} to {results['t_e'][1]:.3f} s")
print(f"T_E: {results['t_E'][0]:.3f} to {results['t_E'][1]:.3f} s")
print(f"T_post: {results['t_post'][0]:.3f} to {results['t_post'][1]:.3f} s")
print(f"Peak amplitude: {results['peak_amplitude']:.2f} G")
print(f"Crest factor: {results['crest_factor']:.2f}")

# Generate visualization
fig = plot_shock_analysis(acceleration, time, results)
fig.savefig('shock_analysis.png')
```

## API Reference

### Main Functions

#### `analyze_shock(signal, time) -> dict`
Convenience wrapper that computes all shock features in one call.

**Parameters:**
- `signal`: numpy array of measurement values (e.g., acceleration in G)
- `time`: numpy array of corresponding time values in seconds

**Returns:** Dictionary with keys:
- `'noise_floor_rms'`: float - RMS of pre-shock noise
- `'t_pre'`: tuple[float, float] - (start_time, end_time) of pre-shock interval
- `'t_e'`: tuple[float, float] - shock duration interval
- `'t_E'`: tuple[float, float] - energy concentration interval  
- `'t_post'`: tuple[float, float] - post-shock interval
- `'crest_factor'`: float - computed CF = A_pk / RMS
- `'peak_amplitude'`: float - maximum absolute amplitude
- `'peak_time'`: float - time of peak amplitude

#### `plot_shock_analysis(signal, time, results) -> Figure`
Generate visualization of shock analysis results with annotated time regions.

### Individual Functions

For more control, use individual functions:

```python
from shock_pulse_analysis import (
    detect_noise_floor,
    compute_irms,
    compute_crest_factor,
    find_t_pre,
    find_t_e,
    find_t_E,
    find_t_post,
)

# Step-by-step analysis
noise_rms = detect_noise_floor(signal, time)
irms = compute_irms(signal, time)
t_pre = find_t_pre(signal, time, irms, noise_rms)
t_e = find_t_e(signal, time, irms, noise_rms)
crest_factor = compute_crest_factor(signal, time, t_e)
t_E = find_t_E(signal, time, t_e, crest_factor)
t_post = find_t_post(signal, time, t_e, noise_rms)
```

## Features

- **Noise Floor Detection**: Automatically identifies pre-shock noise floor levels
- **Time Interval Identification**: Computes T_pre, T_e, T_E, and T_post per MIL-STD-810H specifications
- **Zero-Crossing Based Boundaries**: T_e boundaries use zero-crossings as specified in MIL-STD-810H
- **Instantaneous RMS**: Point-by-point absolute value after DC removal
- **Crest Factor Calculation**: Windowed crest factor computation (T_e/10 intervals)
- **Visualization**: Publication-ready plots with annotated time regions

## MIL-STD-810H Compliance

This package implements the shock pulse characterization methods from:
- MIL-STD-810H Change 1, Method 516.8, Annex A: "Characterizing Transient Time Histories"
- MIL-STD-810H Change 1, Method 516.8, Annex B: "Identification of Characteristic Shock Parameters"

Key implementation details:
- T_e starts and ends at zero-crossings per §3.2
- T_E is defined by first/last occurrence of |a(t)| > A_pk/CF per §1.3.3
- Crest factor computed in T_e/10 intervals, maximum value used per §1.3.2

## Development

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m unittest discover tests/

# Run with coverage
python -m coverage run -m unittest discover tests/
python -m coverage report

# Code formatting
black src/ tests/
flake8 src/ tests/
```

## Reference

This package implements methods described in:

**MIL-STD-810H w/CHANGE 1, Method 516.8 Annex A and B**
- Annex A: Measurement System Characterization and Basic Processing
- Annex B: Guidelines for Additional Shock Time History Validation and Processing

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please read the contributing guidelines and submit pull requests.
