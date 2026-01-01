"""
Data input/output utility module.

This module provides functions for loading shock data from various formats
and exporting analysis results.

Supported input formats:
    - CSV files
    - ASCII/text files
    - MATLAB .mat files (scipy.io)
    - UFF (Universal File Format) - future

Supported output formats:
    - JSON (analysis results)
    - CSV (time series and results)

Functions:
    load_csv: Load signal data from CSV file.
    load_ascii: Load signal data from ASCII/text file.
    load_mat: Load signal data from MATLAB .mat file.
    export_results_json: Export analysis results to JSON.
    export_results_csv: Export analysis results to CSV.
    save_processed_signal: Save processed signal data.
"""

from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt


def load_csv(
    filepath: Union[str, Path],
    time_column: Optional[str] = None,
    signal_column: Optional[str] = None,
    sample_rate: Optional[float] = None,
    skip_rows: int = 0,
    delimiter: str = ",",
) -> Tuple[
    npt.NDArray[np.floating[Any]], float, Optional[npt.NDArray[np.floating[Any]]]
]:
    """Load signal data from a CSV file.

    Args:
        filepath: Path to CSV file.
        time_column: Column name for time data (optional if sample_rate given).
        signal_column: Column name for signal data (or first numeric column).
        sample_rate: Sample rate in Hz (if not computing from time column).
        skip_rows: Number of header rows to skip.
        delimiter: Column delimiter (default comma).

    Returns:
        Tuple of (signal_array, sample_rate, time_array) where time_array
        is None if computed from sample_rate.

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If required columns not found.

    Example:
        >>> signal, fs, time = load_csv("shock_data.csv", sample_rate=102400)
        >>> signal, fs, time = load_csv(
        ...     "data.csv", time_column="Time", signal_column="Accel"
        ... )
    """
    import pandas as pd

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Load based on whether column names are provided
    if time_column or signal_column:
        # Use pandas for named columns
        df = pd.read_csv(filepath, delimiter=delimiter)

        if signal_column:
            if signal_column not in df.columns:
                raise ValueError(f"Signal column '{signal_column}' not found")
            signal = df[signal_column].values.astype(np.float64)
        else:
            # Use first numeric column
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                raise ValueError("No numeric columns found")
            signal = df[numeric_cols[0]].values.astype(np.float64)

        time_array: Optional[npt.NDArray[np.floating[Any]]] = None
        if time_column:
            if time_column not in df.columns:
                raise ValueError(f"Time column '{time_column}' not found")
            time_array = df[time_column].values.astype(np.float64)
            # Compute sample rate from time array
            if len(time_array) > 1:
                dt = np.median(np.diff(time_array))
                sample_rate = 1.0 / dt

        if sample_rate is None:
            raise ValueError("Either sample_rate or time_column must be provided")

        return signal, sample_rate, time_array
    else:
        # Simple numeric loading with numpy
        data = np.loadtxt(
            filepath, delimiter=delimiter, skiprows=skip_rows, ndmin=2
        )

        # Handle single column data
        if data.ndim == 1:
            signal = data.astype(np.float64)
        else:
            signal = data[:, 0].astype(np.float64)

        if sample_rate is None:
            raise ValueError("sample_rate required when not using column names")

        return signal, sample_rate, None


def load_ascii(
    filepath: Union[str, Path],
    sample_rate: float,
    skip_rows: int = 0,
    column_index: int = 0,
) -> npt.NDArray[np.floating[Any]]:
    """Load signal data from ASCII/text file.

    Assumes single column of data or specified column index.

    Args:
        filepath: Path to ASCII file.
        sample_rate: Sample rate in Hz.
        skip_rows: Number of header rows to skip.
        column_index: Column index if multiple columns (default 0).

    Returns:
        Signal array.

    Raises:
        FileNotFoundError: If file does not exist.

    Example:
        >>> signal = load_ascii("shock.txt", sample_rate=102400, skip_rows=1)
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Load data using numpy
    data = np.loadtxt(filepath, skiprows=skip_rows, ndmin=2)

    # Handle 1D vs 2D data
    if data.ndim == 1:
        signal = data.astype(np.float64)
    else:
        signal = data[:, column_index].astype(np.float64)

    return signal


def load_mat(
    filepath: Union[str, Path],
    signal_var: Optional[str] = None,
    sample_rate_var: Optional[str] = None,
    sample_rate: Optional[float] = None,
) -> Tuple[npt.NDArray[np.floating[Any]], float]:
    """Load signal data from MATLAB .mat file.

    Args:
        filepath: Path to .mat file.
        signal_var: Variable name for signal data (auto-detect if None).
        sample_rate_var: Variable name for sample rate (optional).
        sample_rate: Sample rate in Hz if not in file.

    Returns:
        Tuple of (signal_array, sample_rate).

    Raises:
        FileNotFoundError: If file does not exist.
        KeyError: If required variables not found.

    Example:
        >>> signal, fs = load_mat(
        ...     "shock_data.mat", signal_var="accel", sample_rate=102400
        ... )
    """
    from scipy.io import loadmat

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Load MAT file
    mat_data = loadmat(filepath)

    # Filter out MATLAB metadata keys (start with __)
    data_vars = {k: v for k, v in mat_data.items() if not k.startswith("__")}

    # Get signal data
    if signal_var:
        if signal_var not in data_vars:
            raise KeyError(f"Signal variable '{signal_var}' not found in MAT file")
        signal = np.asarray(data_vars[signal_var], dtype=np.float64).flatten()
    else:
        # Auto-detect: use first numeric array variable
        for var_name, var_data in data_vars.items():
            if isinstance(var_data, np.ndarray) and var_data.size > 1:
                signal = np.asarray(var_data, dtype=np.float64).flatten()
                break
        else:
            raise KeyError("No suitable signal variable found in MAT file")

    # Get sample rate
    fs: float
    if sample_rate_var:
        if sample_rate_var not in data_vars:
            raise KeyError(
                f"Sample rate variable '{sample_rate_var}' not found in MAT file"
            )
        fs = float(np.asarray(data_vars[sample_rate_var]).flatten()[0])
    elif sample_rate is not None:
        fs = sample_rate
    else:
        raise ValueError("Either sample_rate_var or sample_rate must be provided")

    return signal, fs


def export_results_json(
    results: Any,
    filepath: Union[str, Path],
    indent: int = 2,
    include_metadata: bool = True,
) -> None:
    """Export analysis results to JSON file.

    Args:
        results: AnalysisResults object or dict to export.
        filepath: Output file path.
        indent: JSON indentation (default 2).
        include_metadata: Whether to include metadata (default True).

    Example:
        >>> export_results_json(results, "analysis_results.json")
    """
    import json
    from datetime import datetime

    # Convert results to dict if needed
    if hasattr(results, "to_dict"):
        data = results.to_dict()
    elif hasattr(results, "__dict__"):
        data = results.__dict__.copy()
    else:
        data = dict(results)

    # Convert numpy arrays to lists for JSON serialization
    def convert_numpy(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_numpy(item) for item in obj]
        return obj

    data = convert_numpy(data)

    # Add metadata if requested
    if include_metadata:
        output = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "package": "shock_pulse_analysis",
            },
            **data,
        }
    else:
        output = data

    # Write to file
    filepath = Path(filepath)
    with open(filepath, "w") as f:
        json.dump(output, f, indent=indent)


def export_results_csv(
    results: Any,
    filepath: Union[str, Path],
    include_header: bool = True,
) -> None:
    """Export analysis results to CSV file.

    Exports key metrics in a flat CSV format suitable for spreadsheets.

    Args:
        results: AnalysisResults object or dict to export.
        filepath: Output file path.
        include_header: Whether to include column header (default True).

    Example:
        >>> export_results_csv(results, "analysis_results.csv")
    """
    import csv

    # Convert results to dict if needed
    if hasattr(results, "to_dict"):
        data = results.to_dict()
    elif hasattr(results, "__dict__"):
        data = results.__dict__.copy()
    else:
        data = dict(results)

    # Flatten any nested structures and convert numpy types
    flat_data = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            if value.size == 1:
                flat_data[key] = float(value.flatten()[0])
            else:
                # Skip arrays for CSV (not suitable for flat format)
                continue
        elif isinstance(value, (np.floating, np.integer)):
            flat_data[key] = float(value)
        elif isinstance(value, dict):
            # Skip nested dicts
            continue
        else:
            flat_data[key] = value

    filepath = Path(filepath)
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)

        if include_header:
            writer.writerow(flat_data.keys())

        writer.writerow(flat_data.values())


def save_processed_signal(
    signal: npt.NDArray[np.floating[Any]],
    sample_rate: float,
    filepath: Union[str, Path],
    time: Optional[npt.NDArray[np.floating[Any]]] = None,
    format: str = "csv",
) -> None:
    """Save processed signal data to file.

    Args:
        signal: Signal array to save.
        sample_rate: Sample rate in Hz.
        filepath: Output file path.
        time: Optional time array (computed from sample_rate if None).
        format: Output format - 'csv', 'npy', or 'txt'.

    Example:
        >>> save_processed_signal(filtered_signal, fs, "processed.csv")
    """
    filepath = Path(filepath)
    signal = np.asarray(signal, dtype=np.float64)

    # Generate time array if not provided
    if time is None:
        time = np.arange(len(signal)) / sample_rate

    if format == "csv":
        # Save as CSV with time and signal columns
        data = np.column_stack([time, signal])
        header = "time,signal"
        np.savetxt(filepath, data, delimiter=",", header=header, comments="")
    elif format == "npy":
        # Save as numpy binary
        np.save(filepath, signal)
    elif format == "txt":
        # Save as simple text (signal only)
        np.savetxt(filepath, signal)
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'csv', 'npy', or 'txt'.")
