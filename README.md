# shock-pulse-analysis

A Python package for determining time domain features related to shock pulses as described in MIL-STD-810H Change 1, Method 516.8 Annex A and B.

## Overview

This package provides tools for identifying key temporal features from shock pulse time series data:

- **Measurement system noise floor** - Detection and characterization of the instrumentation noise floor
- **$T_{pre}$** - The time interval preceding the shock pulse
- **$T_{e}$** - The shock duration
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
from shock_pulse_analysis import ShockPulseAnalyzer

# Load your shock data
time = np.linspace(0, 2.5, 256000)  # Example: 2.5 seconds at 102.4 kHz
acceleration = ...  # Your acceleration data in G

# Create analyzer and run analysis
analyzer = ShockPulseAnalyzer()
results = analyzer.analyze_shock(acceleration, sample_rate=102400)

# Access results
print(f"T_pre: {results.t_pre:.3f} s")
print(f"T_e: {results.t_e:.3f} s")
print(f"T_E: {results.t_E:.3f} s")
print(f"T_post: {results.t_post:.3f} s")
print(f"Peak amplitude: {results.peak_amplitude:.2f} G")
print(f"Crest factor: {results.crest_factor:.2f}")
```

## Features

- **Noise Floor Detection**: Automatically identifies pre-shock and post-shock noise floor levels using statistical methods
- **Time Interval Identification**: Computes T_pre, T_e, T_E, and T_post per MIL-STD-810H specifications
- **Instantaneous RMS**: Point-by-point RMS computation for signal analysis
- **Crest Factor Calculation**: Windowed crest factor computation for energy concentration analysis
- **Validation Functions**: Velocity/displacement integration checks to validate measurement integrity
- **Flexible Input**: Supports NumPy arrays and Pandas DataFrames

## Documentation

See the `docs/` directory for detailed documentation:
- [API Reference](docs/api_reference.md)
- [MIL-STD-810H Summary](docs/mil_std_810h_summary.md)
- [Examples](docs/examples.md)

## Development

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m unittest discover tests/

# Run tests with coverage
coverage run -m unittest discover tests/
coverage report
coverage html

# Format code
black src/ tests/
isort src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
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
