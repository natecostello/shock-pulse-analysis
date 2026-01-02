#!/usr/bin/env python
"""Verify interval contiguity after zero-crossing fix."""
import numpy as np
from src.shock_pulse_analysis.core.intervals import analyze_shock

# Load test data
signal = np.load("tests/data/810_case_signal.npy")
time = np.load("tests/data/810_case_time.npy")

# Run analysis
results = analyze_shock(signal, time)

print("Interval Analysis Results:")
print(f'  T_pre:  {results["t_pre"][0]:.6f} -> {results["t_pre"][1]:.6f} s')
print(f'  T_e:    {results["t_e"][0]:.6f} -> {results["t_e"][1]:.6f} s')
print(f'  T_E:    {results["t_E"][0]:.6f} -> {results["t_E"][1]:.6f} s')
print(f'  T_post: {results["t_post"][0]:.6f} -> {results["t_post"][1]:.6f} s')
print()
print("Contiguity Check:")
print(f'  T_pre_end == T_e_start: {results["t_pre"][1] == results["t_e"][0]}')
print(f'  T_e_end == T_post_start: {results["t_e"][1] == results["t_post"][0]}')
print()
print("T_E within T_e:")
print(f'  T_E_start >= T_e_start: {results["t_E"][0] >= results["t_e"][0]}')
print(f'  T_E_end <= T_e_end: {results["t_E"][1] <= results["t_e"][1]}')
