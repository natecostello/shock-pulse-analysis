# Implementation Plan: shock-pulse-analysis Package

## Executive Summary

This document outlines the complete implementation plan for the `shock-pulse-analysis` Python package following Test-Driven Development (TDD) methodology and compliance with PEP standards. The package will identify time domain features of shock pulses as specified in MIL-STD-810H Change 1, Method 516.8 Annex A and B.

## 1. Package Overview

**Package Name**: shock-pulse-analysis  
**Version**: 0.0.0  
**Target Python**: >=3.8  
**License**: MIT  

**Core Features to Implement**:
1. **Measurement system noise floor detection**
2. **$T_{pre}$**: Time interval preceding the shock pulse
3. **$T_{e}$**: Shock duration 
4. **$T_{E}$**: Interval within shock duration with highest energy concentration
5. **$T_{post}$**: Time from shock termination until signal approaches noise floor

## 2. Technical Requirements from MIL-STD-810H

### 2.1 Simple Shock Definition

**From MIL-STD-810H Section 1.2 (Annex A):**

A "simple shock" is defined by a measurement (e.g., acceleration) with three characteristic regions:

a. **An initial low amplitude stationary random measurement** termed the measurement system noise floor.

b. **A series of erratic high amplitude decaying measurement amplitudes** termed the shock.

c. **A comparatively low level stationary measurement** at or just above the instrumentation noise floor termed the post-shock noise floor.

**IMPORTANT NOTE**: If periodic components or non-Gaussian behavior are present in the measurement system noise floor, the signal conditioning system needs to be examined. If periodic components are present in the post-shock noise floor but the general amplitude is relatively stationary, it is indicative of mounting/materiel resonance response. A trained analyst needs to decide the importance of such resonance information in a laboratory test specification. This decision should be based upon the lowest mounted fundamental frequency of the materiel. In general, shock information should not be unduly extended in order to accommodate the full extent of the resonant "ringing" behavior.

### 2.2 Measurement System Noise Floor Detection

**From MIL-STD-810H Section 1.1 (Annex A) - Signal-to-Noise Ratio Requirements:**

The voltage based SNR must be ≥60dB:

$$SNR = 20\log_{10}(V_{FullScale}/V_{NoiseFloor}) \geq 60 \text{ dB}$$

**Verification of Alias Rejection:**
- Establish dynamic range within pass band in terms of SNR
- Once sufficient SNR is verified, establish alias rejection characteristics using input sine wave with magnitude of 0.5 * full scale range
- Confirm alias rejection is sufficient using IEEE 1057 sine wave test procedure or inspection of time domain data

**From Annex B Section 3.2 - Using Instantaneous RMS for Noise Floor Identification:**

From the instantaneous RMS analysis, it is clear that the "signal" approaches 40 dB, while the "noise floor" is on the order of 3 dB, roughly a signal-to-noise ratio of 37 dB.

An estimate of the measurement system noise floor level will be useful in establishing $T_{post}$. If arbitrary specification of $a_{irms}(t)$ levels is not feasible, then a relatively robust way of specifying the end of a shock and the beginning of the post-shock noise floor is to:

1. Begin at the end of the measured data, T
2. Compute the mean rms signal level until a noticeable change in level is apparent
3. This can be accomplished by selecting an averaging time (e.g., ~5 percent of the estimated duration of the shock)
4. Compute a moving average of time history values in the measurement system noise floor and post-shock noise floor
5. The average is shifted at least ten times within an averaging time window and ideally computing the average at each time point
6. Usually, plotting these rms levels leads to simple identification of $T_{post}$

**Specifying the Normalized Random Error:**

The error is given by: $\epsilon_r = 1/(2\sqrt{BT})$ where B is the bandwidth and T is the averaging time.

A 95 percent confidence interval is defined by:

$$\hat{\sigma}_x(1 - 2\epsilon_r) \leq \sigma_x \leq \hat{\sigma}_x(1 + 2\epsilon_r)$$

For $\epsilon_r \approx 0.025$, then: $0.95\hat{\sigma}_x \leq \sigma_x \leq 1.05\hat{\sigma}_x$

Estimating both the measurement system noise floor and post-shock noise floor levels (standard deviations) for a specified normalized random error (e.g., 0.025), computing the 95 percent confidence intervals and determining the degree of overlap of the measurement system noise floor and post-shock noise floor confidence intervals can provide an analytical criterion for specifying the end of a shock.

### 2.3 Time Interval Definitions

#### 2.3.1 $T_{pre}$ (Pre-shock duration)

**From MIL-STD-810H Section 1.3 (Annex A):**

The first time interval $T_{pre}$ is usually well defined and occurs prior to the shock where the measurement represents the measurement system noise floor.

**Processing Guidance:**

In general, for further processing it is convenient, if possible, to select the interval $T_{pre}$ of duration equal to $T_{post}$ and these intervals should be reasonably comparable or equal in length to $T_{e}$. The same amount of "time/amplitude" information is available in all three intervals.

**Key Requirement**: The pre-shock noise floor should display stationary random behavior without periodic components. If periodic components or non-Gaussian behavior are present, the signal conditioning system needs to be examined.

#### 2.3.2 $T_{e}$ (Shock duration)

**From MIL-STD-810H Section 1.3 (Annex A):**

The second interval $T_{e}$ is termed the shock duration and is defined as the duration from the zero crossing for the first measurement acceleration "above the instrumentation noise floor" until the perceived "termination" of the shock. This interval contains the interval with the highest concentration of energy, $T_E$.

**From Section 1.3.1 - Calculation of $T_e$:**

**Historical Definition** (reference only): 
The shock duration $T_e$ was historically defined as "the minimum length of continuous time that contains the root-mean-square (RMS) time history amplitudes exceeding in value ten percent of the peak RMS amplitude associated with the shock event. The short-time averaging time for the unweighted RMS computation is assumed to be between ten and twenty percent of $T_e$."

**Current Definition** (use this):
$T_e$ is now defined from the zero crossing for the first measurement acceleration "above the instrumentation noise floor" until the perceived "termination" of the shock. This parameter provides a reasonable bound on the interval in which the reference time history contains measurable energy levels above the noise floor.

**Default Calculation (if $T_e$ not provided):**

$$T_e = \frac{2.5}{f_{min}}$$

where $f_{min}$ is the lowest frequency in the reference SRS (this will allow a minimum duration sufficient to allow up to 5 half-cycles of the lowest frequency component in the reference time history).

**Note**: $T_e$ includes both the primary "concentration of energy" and an "extension of energy" duration.

**For Synthesis**: In synthesizing the reference pulse for an SRS based laboratory test, the user should set the window length (time-domain block size) containing the reference signal to $T_e$ or the nearest programmable interval greater than $T_e$. Observe that unlike the field measurements, the noise floor of the synthesized signal will actually be zero. Zero padding outside of the interval $T_e$ will have no effect on the SRS computation.

#### 2.3.3 $T_{E}$ (Energy concentration duration)

**From MIL-STD-810H Section 1.3 (Annex A):**

$T_E$ is defined as the minimum length of time that contains any time history magnitudes exceeding in absolute value:

$$\frac{|A_{pk}|}{CF}$$

where $A_{pk}$ is the peak amplitude (validated) and CF is the crest factor.

**From Section 1.3.2 - Calculation of $T_E$:**

$T_E$ represents a "concentration of energy" duration.

**Historical Definition** (reference only):
$T_E$ was historically defined to be the minimum length of time that contains any time history magnitudes exceeding in absolute value one-third of the shock peak magnitude absolute value, i.e., $\frac{A_{pk}}{3}$, associated with the reference time history. This assumes the shock peak amplitude $A_{pk}$ has been validated (e.g., it is not an "instrumentation noise spike").

**Current Definition Using Crest Factor:**

A definition of $T_E$ that considers the crest factor:

$$CF = \frac{A_{pk}}{RMS}$$

associated with the single shock or shock data ensemble from the reference SRS is defined. The crest factor is computed in small intervals over the duration $T_e$ (e.g., $T_e/10$), and the "maximum crest factor" computed on the individual intervals is defined as CF.

This yields a revised definition of $T_E$ based on the minimum length of time that contains any time history magnitudes exceeding in absolute value $\frac{A_{pk}}{CF}$.

**Justification**: Even though the crest factor is a stationary random vibration concept applied when Gaussian or particularly non-Gaussian time histories are considered in stationary random vibration, it can be justified for use in terms of a shock if it is realized that peak amplitudes are of a random nature and come at random times. All amplitudes less than the last amplitude greater than $\frac{A_{pk}}{CF}$ define a time of between greater energy concentration and lesser energy concentration that can be quite robust.

**Analyst Caution**: The analyst must however be immune from selecting a random amplitude spike time far from the major energy concentration, i.e., too strict an application of the concept for determining $T_E$.

**Sensitivity Analysis**: Generally, the larger the CF the greater $T_E$, so selection of several CFs and comparing $T_E$s is recommended. For several shocks (i.e., an ensemble), varying CF and assembling a table of $T_E$s should provide the analyst a robust method for establishing duration $T_E$ for synthesis. Plots of CF versus $T_E$ would indicate the sensitivity between the two variables.

**Default Value (if $T_E$ not provided):**

The test operator should assume the CF to be 3, and synthesize a pulse such that $T_E$ for the synthesized reference time history is characterized by $T_E$ based on the minimum length of time that contains any time history magnitudes exceeding in absolute value of $\frac{A_{pk}}{3}$.

**Tolerance Requirement:**

Having established a nominal value for $T_E$, the synthesis of a representative pulse shall have a tolerance of:

$$0.8 T_E \leq T_E \leq 1.2 T_E$$

**Example from MIL-STD Figure 516.8A-3:**

For the typical simple shock example:
- $T_e = 0.943$ sec (identified by dashed lines between 0.617 and 1.56 seconds)
- Maximum crest factor, computed in intervals of $T_e/10$, was computed to be $CF \approx 5$
- $\frac{|A_{pk}|}{CF}$ is identified by horizontal lines based on $CF \approx 5$ and $A_{pk} = 98.17$ G (that occurred at time $T_{pk} = 0.735$ sec)
- $T_E \approx 0.230$ sec is identified by the interval between:
  - First occurrence of $\frac{|A_{pk}|}{CF}$ at approximately 0.625 seconds
  - Last occurrence of $\frac{|A_{pk}|}{CF}$ at approximately 0.860 seconds

#### 2.3.4 $T_{post}$ (Post-shock duration)

**From MIL-STD-810H Section 1.3 (Annex A):**

The third time interval $T_{post}$ is the time from the "termination" of the shock until the measurement signal approaches or reaches levels of the measurement system noise floor.

**Important Note**: In general, shocks over reasonable characterization/identification times seldom decay to the levels of the pre-shock noise floor. This third time interval can be termed the post-shock noise floor that is above, but includes the measurement system noise floor.

**From Annex B Section 3.2 - Determining $T_{post}$:**

Relative to identifying the time of the beginning of the post-shock noise floor $T_{post}$, it is a matter for an experienced analyst in concert with the objectives of the shock assessment.

**Key Observation**: Almost assuredly, post-shock instantaneous rms is greater than the pre-shock instantaneous rms, i.e.:

$$a_{irms}(T_{post}) \geq a_{irms}(t) \text{ for } t \leq T_{pre}$$

since the measurement seldom returns to the measurement system noise floor levels because of change of boundary conditions as a result of the shock.

**Ringing Behavior Decision**: If there is indication of periodic behavior in the time trace for $t \geq T_{pk}$, the analyst must decide if analysis over this periodic "ringing" behavior is important for the shock specification. For SRS shock synthesis, it will be difficult to capture such periodic behavior and duplicate it in testing. For waveform replication, this periodic "ringing" behavior should be retained over a minimum of ten cycles if possible.

**Recommended Method for "Well-Behaved" Shocks:**

For establishing the end of the range of $T_e$ for a simple "well-behaved" (i.e., sharply decaying) shocks, it is recommended that the analyst examine times t at which:

$$a_{irms}(t) \text{ for } t \geq T_{pk}$$

is at least 20 dB (preferably 40 dB) below $a_{irms}(T_{pk})$, and based upon judgment, select the zero-crossing for defining the end of beginning of $T_e$ (or beginning of $T_{post}$).

**General Guidance**: Criteria for defining and automatically determining $T_{post}$ are left to the discretion of the analyst, and selection of $T_{post}$ is much more inconsequential in analysis than selection of $T_{pre}$.

**Alternative Method Without Instantaneous RMS:**

If such computation and subsequent displays are not available, the assessment for the end of the shock and beginning of the post-shock noise floor can be determined based on examination of a representative sample of the positive and negative peaks in the time history (usually starting from the end of the measurement and avoiding single spurious "noise spikes") without regard to sign.

In this case, the maximum peak (positive or negative) can be estimated in absolute units, and then a -20 dB, -30 dB, and -40 dB level down from the validated peak $A_{pk}$, estimated by:

$$A = A_{pk} \times 10^{-y/20}$$

for y the desired dB decrement, and A representing either a positive or negative peak.

**Diagnostic Note**: Excessive noise that may not be Gaussian in form in the post-shock noise floor may be an indication of a degraded instrumentation signal conditioning system as a result of the shock (e.g., broken accelerometer sensing element, amplifier slew rate exceeded, etc.). In this case, the post-shock integrity of the measurement system needs to be validated.

### 2.4 Key Processing Methods

#### 2.4.1 Instantaneous RMS Computation

**From Annex B Section 3.2:**

The "instantaneous rms" provides useful information that may not be apparent from examining the amplitude time history. In order to establish shock time intervals for processing, it is useful to consider the "instantaneous rms" of a measurement level.

**Definition:**

For the measurement $a(t)$ where $0 \leq t \leq T$, the instantaneous rms level is defined over the same interval as follows:

$$a_{irms}(t) = \sqrt{a^2(t)} \text{ for } 0 \leq t \leq T$$

where "irms" stands for "instantaneous root-mean-square level".

**Critical Preprocessing**: It is assumed that any DC offset in a digitized measurement signal $a(t)$ has been removed prior to computing $a_{irms}$.

**Peak Amplitude Identification**: Observe that $a_{irms}$ is computed point by point. Therefore, $A_{pk}$ as referenced in the method will be the maximum computed $a_{irms}$.

**Signal-to-Noise Analysis**: From instantaneous RMS analysis, typical signals approach 40 dB while the "noise floor" is on the order of 3 dB, roughly a signal-to-noise ratio of 37 dB.

**Smoothing Recommendation**: Because of the need to balance the normalized random error with the normalized bias error to determine optimum averaging times, it is not recommended that the instantaneous rms values be smoothed through short-time-averaging.

#### 2.4.2 Crest Factor Computation

**From MIL-STD-810H Section 1.3.2 (Annex A):**

The crest factor is defined as:

$$CF = \frac{A_{pk}}{RMS}$$

**Computation Method:**

The crest factor is computed in small intervals over the duration $T_e$ (e.g., $T_e/10$), and the "maximum crest factor" computed on the individual intervals is defined as CF.

**Application to Shock Analysis**: Even though the crest factor is a stationary random vibration concept applied when Gaussian or particularly non-Gaussian time histories are considered in stationary random vibration, it can be justified for use in terms of a shock if it is realized that peak amplitudes are of a random nature and come at random times.

**Relationship to $T_E$**: Generally, the larger the CF the greater $T_E$, so selection of several CFs and comparing $T_E$s is recommended.

### 2.5 Validation Criteria

#### 2.5.1 Velocity and Displacement Integration

**From Annex B Section 3.3:**

Two steps are necessary for examining an unprocessed acceleration time history for purposes of validation:

**Step 1 - Define Bandwidth:**
The first step is to clearly define the bandwidth of the measurement time history. The signal conditioning configuration and the ESD estimate will be helpful. The time history bandwidth will determine if TWR is a laboratory test option.

**Step 2 - Integration for Physical Sense:**

Velocity can usually be determined from direct integration of the shock acceleration after the shock has had its mean removed (velocity begins at zero and ends at zero), or has been high pass filtered to remove any DC component and other very low frequency information.

Subsequent removal of the velocity mean or DC information in the velocity allows integration of the velocity to get displacement.

**Minimum Requirement**: Shock acceleration time traces should be integrated to provide velocity, and the velocity should have a clear physical interpretation, e.g.:
- Oscillatory behavior
- Near zero velocity at the "beginning" and the "end" of the shock

**Sensitivity**: Velocity tends to be quite sensitive to sensor or signal conditioning anomalies that invalidate measurements.

**Extended Requirement**: Integration of the velocity to obtain displacement should be considered an extended requirement, and reasonable values for displacement should be apparent.

**Form Check**: The form of velocity (or displacement) with respect to oscillatory behavior needs to be examined for reasonableness. That is, a form of velocity that displays little oscillatory behavior should be suspect.

**Good Validation Indicators:**
1. Reasonableness of peak amplitudes and range from positive to negative values
2. Distinct and substantial oscillatory behavior during the "shock"
3. Characteristic pre- and post-shock noise floor behavior

**If Validation Fails**: At this point in the analysis, if the velocity and displacement validation checks (particularly the velocity validation check) do not seem to correspond with the physics of the test, a detailed investigation of the reason for this discrepancy must be instigated. For example, velocities that are not physically realizable call for such an investigation.

#### 2.5.2 Detection of Signal Anomalies

**From Annex B Section 4:**

The variation in time history form can be substantial and requires the judgment of an analyst. Typical anomalous time histories related to signal conditioning or transducer problems include:

**Types of Anomalies to Detect:**

1. **Clipping**: Measurement input overdriving the signal conditioning with clipping (flat tops/bottoms)

2. **Missing/Noisy Signals**: Noisy or missing measurement signals (could be from loose connector or missing sensor)

3. **Combined Problems**: Combination amplifier overdriving and noise corruption

**Action Required**: Based on detection of these anomalies, all such time histories must be rejected and the source of the problem identified before continuing to make measurements.

**Limited Recovery**: Measurement time histories with a few clearly identified noise "spikes" may often be "corrected" by a trained analyst and used, but systematic anomalies require rejection.

## 3. Package Structure

```
shock-pulse-analysis/
├── README.md
├── LICENSE
├── setup.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── .env.example
├── src/
│   └── shock_pulse_analysis/
│       ├── __init__.py
│       ├── main.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── noise_floor.py         # Noise floor detection
│       │   ├── time_intervals.py      # T_pre, T_e, T_E, T_post identification
│       │   ├── instantaneous_rms.py   # Instantaneous RMS computation
│       │   ├── crest_factor.py        # Crest factor computation
│       │   └── validators.py          # Validation functions
│       └── utils/
│           ├── __init__.py
│           ├── signal_processing.py   # Signal processing utilities
│           ├── data_io.py             # Input/output handling
│           └── plotting.py            # Visualization utilities
├── tests/
│   ├── __init__.py
│   ├── test_main.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── test_noise_floor.py
│   │   ├── test_time_intervals.py
│   │   ├── test_instantaneous_rms.py
│   │   ├── test_crest_factor.py
│   │   └── test_validators.py
│   └── utils/
│       ├── __init__.py
│       ├── test_signal_processing.py
│       ├── test_data_io.py
│       └── test_plotting.py
├── docs/
│   ├── README.md
│   ├── api_reference.md
│   ├── examples.md
│   └── mil_std_810h_summary.md
├── examples/
│   ├── demo.ipynb
│   └── basic_usage.py
└── notebooks/
    └── package_demonstration.ipynb
```

## 4. Implementation Phases (TDD Approach)

### Phase 1: Project Setup & Infrastructure
**Priority**: CRITICAL  
**Estimated Duration**: 1-2 hours

#### Tasks:
1. **Initialize project structure** ✓
   - Create all directories following standard structure
   - Initialize git repository
   - Create comprehensive .gitignore

2. **Create configuration files**
   - `pyproject.toml` with black, isort, mypy configurations
   - `setup.py` for package installation
   - `requirements.txt` (numpy, scipy, pandas, matplotlib)
   - `requirements-dev.txt` (black, flake8, mypy, isort, coverage)

3. **Set up virtual environment**
   - Create and activate venv
   - Install all dependencies
   - Verify installation

4. **Create initial package files**
   - `src/shock_pulse_analysis/__init__.py` with version
   - Empty module files with docstring stubs
   - Empty test files with basic structure

**Validation**: 
- All directories exist
- Virtual environment activated
- Dependencies installed
- Git initialized

---

### Phase 1.5: Clarify MIL-STD-810H Interpretation Questions
**Priority**: HIGH  
**Estimated Duration**: Discussion/Research

Before proceeding with implementation, the following interpretation questions from MIL-STD-810H need clarification:

#### Questions to Resolve:

1. **T_e Termination Criteria - Zero-Crossing Interpretation** ✅ RESOLVED
   - The standard states: *"Select zero-crossings for the values of a_irms(t) for values of t for which a_irms(t) is 20 dB (or preferably 40 dB) below the peak."*
   - **Answer**: Since a_irms = |a(t)| is always non-negative, there are no "crossings" in the irms domain. The interpretation must be:
     1. Use a_irms to identify the **region** where signal has decayed to -20dB (or -40dB) below peak
     2. Find the actual **zero-crossing of the original signal a(t)** near that region
   - **Implementation**: Find where a_irms drops below threshold, then search for nearest zero-crossing in a(t)

2. **T_e Termination - Post-Threshold Behavior** ✅ RESOLVED
   - Once a_irms drops below the -20dB (or -40dB) threshold, should the algorithm:
     - (a) Immediately mark termination at first crossing? OR
     - (b) Require the signal to *stay* below threshold for some duration (to avoid false termination during complex/multi-pulse shocks)?
   - **Answer**: Use the **last time** the signal drops below threshold (option b)
   - **Rationale**: Complex shocks may have multiple rebounds above threshold; we want the final termination point
   - **Implementation**: Find all points where a_irms < threshold, then identify the last zero-crossing of a(t) after the final threshold exceedance

3. **Instantaneous RMS dB Reference Value** ✅ RESOLVED
   - The standard shows dB plots (Figure 516.8B-3) with *"typical signals approach 40 dB while noise floor is on the order of 3 dB"*
   - **Answer**: Figure 516.8B-3 includes the note "(ref=1grms)"
   - **Reference = 1 grms** (1 G RMS)
   - Formula: `dB = 20 * log10(a_irms / 1.0)`

4. **Representation of Time Intervals** ✅ RESOLVED
   - **Question**: What is the best way to represent T_pre, T_e, T_E, T_post in the API?
   - **Answer**: Provide multiple representations for flexibility:
     - **Time values**: start_time, end_time (in seconds)
     - **Index values**: start_idx, end_idx (sample indices)
     - **Boolean mask**: array of True/False for each sample
   - **Rationale**: Different use cases need different representations:
     - Times: for plotting, reporting, comparison
     - Indices: for array slicing, direct signal access
     - Masks: for vectorized operations, filtering

5. **Signal Manipulation and Interval Validity** ✅ RESOLVED
   - **Question**: How to maintain validity of interval references when the signal is manipulated (padded, truncated, resampled)?
   - **Use cases to support**:
     - Segmented detrending/offset removal (need to slice by interval)
     - Low-pass filtering with decimation (most common manipulation)
     - Filtering operations are delay-compensated, preserving time alignment
   - **Key insight**: Decimation changes sample_rate and signal length, but **absolute times are invariant**
   - **Design decision**:
     - Store intervals as **absolute time values** (start_time, end_time in seconds) — primary representation
     - **Derive indices and masks on-demand** from times + current sample_rate
     - Interval object stores the sample_rate it was computed with
     - Provide `time_shift(dt_seconds)` for padding/truncation adjustments
       - Index shift is just `time_shift(n_samples / sample_rate)` — no separate method needed
     - Provide utility functions:
       - `to_indices(sample_rate) -> (start_idx, end_idx)`
       - `to_slice(sample_rate) -> slice`
       - `to_mask(sample_rate, length) -> np.ndarray[bool]`
   - **Validation**: Optionally validate that computed indices fall within signal bounds

**Actions**:
- [x] Review MIL-STD-810H figures more carefully for visual guidance
- [x] Consider standard practice in similar shock analysis tools
- [ ] Document decisions in code docstrings once resolved

---

### Phase 2: Core Module - Noise Floor Detection
**Priority**: HIGH  
**Estimated Duration**: 3-4 hours

#### Module: `src/shock_pulse_analysis/core/noise_floor.py`

**Functions to Implement**:

1. **`detect_noise_floor(signal, sample_rate, method='rms', window_size=None)`**
   - Compute noise floor level from signal
   - Methods: 'rms', 'std', 'percentile'
   - Return noise floor amplitude and statistics
   
2. **`compute_snr(signal, noise_floor_level, full_scale=None)`**
   - Calculate signal-to-noise ratio in dB
   - Voltage-based: 20*log10(V_fs / V_nf)
   - Return SNR value

3. **`validate_noise_floor(pre_shock_signal, post_shock_signal, tolerance_db=3)`**
   - Compare pre- and post-shock noise floors
   - Check if post-shock within tolerance of pre-shock
   - Return boolean and statistics

#### TDD Sequence:

**Test 1**: `test_detect_noise_floor_with_known_signal`
- Create synthetic signal with known noise floor (e.g., Gaussian noise with σ=0.1)
- Assert detected noise floor ≈ 0.1 within tolerance

**Test 2**: `test_compute_snr_with_known_values`
- Use signal with known full scale and noise floor
- Assert SNR calculation matches expected dB value

**Test 3**: `test_validate_noise_floor_comparison`
- Create pre/post signals with similar noise floors
- Assert validation passes
- Create pre/post with different noise floors
- Assert validation fails

**Test 4**: `test_noise_floor_with_periodic_components`
- Create noise floor with periodic components
- Assert function detects non-Gaussian behavior (warning/flag)

**Test 5**: `test_edge_cases`
- Empty signal → ValueError
- Signal shorter than window → ValueError
- All zeros → handle gracefully

---

### Phase 3: Core Module - Instantaneous RMS
**Priority**: HIGH  
**Estimated Duration**: 2-3 hours

#### Module: `src/shock_pulse_analysis/core/instantaneous_rms.py`

**Functions to Implement**:

1. **`compute_instantaneous_rms(signal, remove_dc=True)`**
   - Compute point-by-point $a_{irms}(t) = \sqrt{a^2(t)}$
   - Optionally remove DC offset first
   - Return irms array same length as input

2. **`find_peak_irms(irms_signal)`**
   - Find maximum instantaneous RMS value ($A_{pk}$)
   - Return peak value and index

3. **`compute_irms_db(irms_signal, reference=1.0)`**
   - Convert irms to dB: 20*log10(irms/reference)
   - Return dB array

4. **`identify_shock_region_from_irms(irms_signal, threshold_db=-20, min_duration=None)`**
   - Identify where irms exceeds threshold relative to peak
   - Used for determining $T_{e}$ boundaries
   - Return start_idx, end_idx

#### TDD Sequence:

**Test 1**: `test_compute_instantaneous_rms_with_dc_offset`
- Create signal with DC offset
- Assert DC is removed when remove_dc=True
- Assert DC retained when remove_dc=False

**Test 2**: `test_find_peak_irms`
- Create signal with known peak location
- Assert correct peak value and index returned

**Test 3**: `test_compute_irms_db_conversion`
- Create irms signal with known values
- Assert dB conversion matches expected values

**Test 4**: `test_identify_shock_region`
- Create synthetic shock with clear boundaries
- Assert identified start/end indices correct

**Test 5**: `test_instantaneous_rms_properties`
- Assert irms is always non-negative
- Assert irms length equals signal length
- Assert irms of zero signal is zero

---

### Phase 4: Core Module - Crest Factor
**Priority**: HIGH  
**Estimated Duration**: 2-3 hours

#### Module: `src/shock_pulse_analysis/core/crest_factor.py`

**Functions to Implement**:

1. **`compute_crest_factor(signal, window_size=None)`**
   - CF = peak / RMS over window
   - If window_size provided, compute in windows
   - Return CF value or array of CF values

2. **`compute_maximum_crest_factor(signal, shock_duration, num_intervals=10)`**
   - Divide shock duration into intervals (e.g., T_e/10)
   - Compute CF in each interval
   - Return maximum CF among intervals

3. **`compute_energy_threshold(peak_amplitude, crest_factor=3.0)`**
   - Calculate $|A_{pk}|/CF$ threshold
   - Used to determine $T_{E}$
   - Return threshold value

#### TDD Sequence:

**Test 1**: `test_compute_crest_factor_sine_wave`
- Pure sine wave has CF ≈ √2 ≈ 1.414
- Assert computed CF matches expected

**Test 2**: `test_compute_crest_factor_gaussian_noise`
- Gaussian noise typically CF ≈ 3-4
- Assert CF in reasonable range

**Test 3**: `test_maximum_crest_factor_varying_signal`
- Create signal with varying characteristics
- Assert maximum CF identified correctly

**Test 4**: `test_compute_energy_threshold`
- Given peak=100, CF=5
- Assert threshold = 20.0

**Test 5**: `test_crest_factor_edge_cases`
- Zero RMS → handle gracefully (inf or None)
- Single value → CF = 1.0

---

### Phase 5: Core Module - Time Intervals
**Priority**: CRITICAL  
**Estimated Duration**: 4-6 hours

#### Module: `src/shock_pulse_analysis/core/time_intervals.py`

**Main Class**: `ShockIntervals`

**Functions to Implement**:

1. **`identify_t_pre(signal, sample_rate, noise_floor_level, threshold_multiplier=4.0)`**
   - Scan from start until signal exceeds threshold
   - threshold = noise_floor_level * threshold_multiplier
   - Find zero crossing of first measurement above noise floor
   - Return duration in seconds and sample index

2. **`identify_t_e(signal, sample_rate, t_pre_idx, noise_floor_level, decay_db=-20)`**
   - From t_pre_idx, scan forward
   - Find where irms decays to decay_db below peak
   - Return duration in seconds and end index

3. **`identify_t_E(signal, sample_rate, t_pre_idx, t_e_idx, crest_factor=3.0)`**
   - Compute peak amplitude in [t_pre_idx:t_e_idx]
   - Compute threshold = peak / CF
   - Find first time exceeding threshold
   - Find last time exceeding threshold
   - Return duration in seconds and indices

4. **`identify_t_post(signal, sample_rate, t_e_idx, noise_floor_level, tolerance=1.5)`**
   - From t_e_idx, scan forward
   - Find where signal approaches tolerance * noise_floor_level
   - Return duration in seconds

5. **`compute_all_intervals(signal, sample_rate, config=None)`**
   - Orchestrate all interval computations
   - Return dictionary with all T values and indices
   - Include metadata (CF, peak, etc.)

6. **`validate_intervals(intervals)`**
   - Check T_E ⊆ T_e
   - Check physical realizability
   - Return validation result and warnings

#### TDD Sequence:

**Test 1**: `test_identify_t_pre_with_synthetic_shock`
- Create signal: noise, then step increase
- Assert t_pre identified at correct sample

**Test 2**: `test_identify_t_e_with_decaying_shock`
- Create shock with exponential decay
- Assert t_e identified when decay reaches threshold

**Test 3**: `test_identify_t_E_with_concentrated_energy`
- Create shock with clear energy concentration
- Assert T_E captures main energy pulse

**Test 4**: `test_identify_t_post_return_to_noise`
- Create shock returning to noise floor
- Assert t_post identified correctly

**Test 5**: `test_compute_all_intervals_integration`
- Run full pipeline on synthetic shock
- Assert all intervals computed correctly
- Assert T_E ⊆ T_e
- Assert T_pre, T_post > 0

**Test 6**: `test_validate_intervals_invalid_data`
- Create invalid interval set (T_E > T_e)
- Assert validation fails with appropriate message

**Test 7**: `test_intervals_with_mil_std_example`
- Use data from Figure 516.8A-3 if available
- Assert results match MIL-STD expected values

---

### Phase 6: Core Module - Validators
**Priority**: MEDIUM  
**Estimated Duration**: 3-4 hours

#### Module: `src/shock_pulse_analysis/core/validators.py`

**Functions to Implement**:

1. **`validate_signal_properties(signal, sample_rate, max_freq=10000)`**
   - Check signal is not clipped (saturation)
   - Check no missing data (NaN, inf)
   - Check sample rate adequate (≥2.5 * max_freq)
   - Return validation dict with pass/fail and messages

2. **`validate_velocity_integration(acceleration, sample_rate, remove_dc=True)`**
   - Integrate acceleration to velocity
   - Check oscillatory behavior
   - Check near-zero at start and end
   - Return validation result and velocity signal

3. **`validate_displacement_integration(velocity, sample_rate, remove_dc=True)`**
   - Integrate velocity to displacement
   - Check physical realizability
   - Return validation result and displacement signal

4. **`detect_signal_anomalies(signal, noise_floor_level)`**
   - Check for spurious spikes
   - Check for clipping patterns
   - Check for sudden discontinuities
   - Return list of anomaly descriptions

5. **`validate_shock_simple(signal, intervals)`**
   - Check shock has three regions (pre, shock, post)
   - Check not a complex shock (multiple events)
   - Return boolean and classification

#### TDD Sequence:

**Test 1**: `test_validate_signal_properties_clean_signal`
- Create clean signal meeting all criteria
- Assert all validations pass

**Test 2**: `test_validate_signal_properties_clipped_signal`
- Create clipped signal (flat tops)
- Assert clipping detected

**Test 3**: `test_validate_velocity_integration_realistic`
- Create acceleration signal with known velocity
- Assert integration produces expected velocity
- Assert oscillatory behavior detected

**Test 4**: `test_validate_velocity_integration_invalid`
- Create acceleration producing unrealistic velocity
- Assert validation fails

**Test 5**: `test_detect_signal_anomalies_spike`
- Inject single spike into signal
- Assert spike detected

**Test 6**: `test_validate_shock_simple_vs_complex`
- Create simple shock → assert classified as simple
- Create complex shock (multiple events) → assert not simple

---

### Phase 7: Utilities Module - Signal Processing
**Priority**: MEDIUM  
**Estimated Duration**: 2-3 hours

#### Module: `src/shock_pulse_analysis/utils/signal_processing.py`

**Functions to Implement**:

1. **`remove_dc_offset(signal)`**
   - Subtract mean from signal
   - Return corrected signal

2. **`apply_high_pass_filter(signal, sample_rate, cutoff_freq, order=4)`**
   - Butterworth high-pass filter
   - Remove very low frequency content
   - Return filtered signal

3. **`integrate_signal(signal, sample_rate, initial_value=0.0)`**
   - Numerical integration (cumulative trapezoidal)
   - Return integrated signal

4. **`compute_moving_average(signal, window_size)`**
   - Smooth signal with moving average
   - Return smoothed signal

5. **`find_zero_crossings(signal, threshold=0.0)`**
   - Find indices where signal crosses threshold
   - Return array of crossing indices

#### TDD Sequence:

**Test 1**: `test_remove_dc_offset`
- Signal with DC=5 → assert mean after removal ≈ 0

**Test 2**: `test_high_pass_filter_removes_dc`
- DC signal → assert filtered signal ≈ 0
- High freq signal → assert mostly preserved

**Test 3**: `test_integrate_signal_constant`
- Constant signal → assert linear ramp
- Known integral → assert matches expected

**Test 4**: `test_moving_average_smoothing`
- Noisy signal → assert variance reduced
- Step function → assert smoothed edges

**Test 5**: `test_find_zero_crossings`
- Sine wave → assert correct crossing count and locations

---

### Phase 8: Utilities Module - Data I/O
**Priority**: MEDIUM  
**Estimated Duration**: 2-3 hours

#### Module: `src/shock_pulse_analysis/utils/data_io.py`

**Functions to Implement**:

1. **`load_signal_from_csv(filepath, time_col=None, signal_col=None)`**
   - Load time series from CSV
   - Support pandas DataFrame or numpy arrays
   - Return time array, signal array, sample_rate

2. **`load_signal_from_numpy(filepath)`**
   - Load from .npy or .npz file
   - Return signal and metadata

3. **`save_results_to_json(results_dict, filepath)`**
   - Save analysis results as JSON
   - Include all intervals, metadata, validation results

4. **`save_results_to_csv(results_dict, filepath)`**
   - Save results as CSV for Excel compatibility

5. **`parse_data_input(data, time=None, sample_rate=None)`**
   - Handle multiple input types (DataFrame, dict, arrays)
   - Validate and standardize format
   - Return signal array and sample_rate

#### TDD Sequence:

**Test 1**: `test_load_signal_from_csv_with_headers`
- Create temp CSV with time and signal columns
- Assert loaded correctly

**Test 2**: `test_load_signal_computes_sample_rate`
- CSV with time column → assert sample_rate computed

**Test 3**: `test_save_and_load_results_json`
- Save results → load → assert identical

**Test 4**: `test_parse_data_input_various_formats`
- Test with numpy array, pandas DataFrame, dict
- Assert all parsed correctly

**Test 5**: `test_data_io_error_handling`
- Invalid file path → FileNotFoundError
- Malformed CSV → ValueError with message

---

### Phase 9: Utilities Module - Plotting
**Priority**: LOW  
**Estimated Duration**: 2-3 hours

#### Module: `src/shock_pulse_analysis/utils/plotting.py`

**Functions to Implement**:

1. **`plot_signal_with_intervals(time, signal, intervals, title=None)`**
   - Plot time series with T_pre, T_e, T_E, T_post highlighted
   - Vertical lines at boundaries
   - Return matplotlib figure

2. **`plot_instantaneous_rms(time, signal, irms, title=None)`**
   - Dual subplot: signal and irms
   - Mark peak irms location

3. **`plot_velocity_displacement(time, accel, velocity, displacement)`**
   - Three subplots stacked
   - Check validation visually

4. **`plot_analysis_summary(time, signal, intervals, irms, validation_results)`**
   - Comprehensive multi-panel plot
   - All key information for report generation

#### TDD Sequence:

**Test 1**: `test_plot_signal_with_intervals_creates_figure`
- Assert figure created without errors
- Assert has expected elements (lines, labels)

**Test 2**: `test_plot_functions_with_mock_data`
- Create synthetic data
- Call all plot functions
- Assert no exceptions raised

---

### Phase 10: Main API and Integration
**Priority**: CRITICAL  
**Estimated Duration**: 3-4 hours

#### Module: `src/shock_pulse_analysis/main.py`

**Main Class**: `ShockPulseAnalyzer`

**Methods**:

1. **`__init__(config=None)`**
   - Initialize with configuration options
   - Set defaults for thresholds, methods, etc.

2. **`analyze_shock(signal, sample_rate, **kwargs)`**
   - Main entry point for analysis
   - Orchestrate entire pipeline:
     - Load/parse data
     - Detect noise floor
     - Compute instantaneous RMS
     - Compute crest factor
     - Identify all time intervals
     - Validate results
   - Return comprehensive results object

3. **`generate_report(results, output_format='json')`**
   - Format results for output
   - Support JSON, CSV, dict formats

4. **`plot_results(results, output_path=None)`**
   - Generate all plots from results
   - Save to file if output_path provided

#### TDD Sequence:

**Test 1**: `test_analyzer_initialization`
- Create analyzer with default config
- Create analyzer with custom config
- Assert configuration applied

**Test 2**: `test_analyze_shock_end_to_end_synthetic`
- Create synthetic shock with known properties
- Run full analysis
- Assert results match expected values

**Test 3**: `test_analyze_shock_with_various_inputs`
- Test with numpy array
- Test with DataFrame
- Test with file path
- Assert all work correctly

**Test 4**: `test_generate_report_formats`
- Generate JSON report → validate structure
- Generate CSV report → validate structure

**Test 5**: `test_full_pipeline_integration`
- Complete realistic scenario
- Check all modules work together
- Verify results physically reasonable

---

### Phase 10.1: Main API - plot_results Integration
**Priority**: MEDIUM  
**Estimated Duration**: 1 hour  
**Depends On**: Phase 9 (Plotting utilities must be implemented first)

#### Method to Implement:

**`plot_results(signal, sample_rate, results, output_path=None)`**
- Generate all plots from results using Phase 9 plotting utilities
- Save to file if output_path provided
- Return matplotlib figure object

#### TDD Sequence:

**Test 1**: `test_plot_results_creates_figure`
- Create synthetic signal and results
- Call plot_results
- Assert figure created without errors

**Test 2**: `test_plot_results_saves_to_file`
- Call plot_results with output_path
- Assert file created

---

### Phase 11: Code Review & Refactoring
**Priority**: HIGH  
**Estimated Duration**: 2-4 hours

#### Rationale:
After all core functionality is implemented, conduct a comprehensive review to ensure
the package is lean, focused, and leverages existing libraries appropriately.

#### Tasks:

1. **Leverage scipy functionality**
   - Replace `remove_dc_offset` linear detrending with `scipy.signal.detrend`
   - Evaluate other custom implementations for scipy equivalents
   - Remove redundant code that duplicates well-tested library functions

2. **Scope Review - Filtering**
   - Evaluate whether filtering functions belong in this package:
     - `apply_highpass_filter` - likely out of scope
     - `apply_bandpass_filter` - likely out of scope
   - Package purpose: **feature extraction** from shock pulses per MIL-STD-810H
   - Users likely have their own preprocessing pipelines
   - Consider deprecating or moving to a separate "extras" module

3. **API Simplification**
   - Review public API for unnecessary complexity
   - Ensure all exported functions directly support MIL-STD-810H analysis
   - Consider removing utility functions that don't add significant value

4. **Dependency Review**
   - Verify all dependencies are necessary
   - Remove unused imports
   - Check for lighter alternatives where appropriate

5. **Code Deduplication**
   - Identify repeated patterns
   - Extract common functionality
   - Ensure DRY principles followed

6. **Performance Review**
   - Profile critical paths
   - Optimize if necessary
   - Document any performance trade-offs

#### Expected Outcomes:
- Leaner, more focused package
- Better leverage of battle-tested scipy functions
- Clearer scope aligned with MIL-STD-810H requirements
- Improved maintainability

---

### Phase 12: Testing & Coverage
**Priority**: CRITICAL  
**Estimated Duration**: 2-3 hours

#### Tasks:

1. **Run all tests**
   ```bash
   python -m unittest discover tests/
   ```

2. **Measure coverage**
   ```bash
   coverage run -m unittest discover tests/
   coverage report
   coverage html
   ```

3. **Verify ≥90% coverage**
   - Identify untested code
   - Add tests to reach target
   - Document any intentional exclusions

4. **Test edge cases**
   - Empty inputs
   - Single-point signals
   - All-zero signals
   - Extremely noisy signals
   - Clipped signals

5. **Integration tests**
   - Full pipeline tests
   - Multiple file formats
   - Various configurations

---

### Phase 13: Code Quality & Compliance
**Priority**: HIGH  
**Estimated Duration**: 1-2 hours

#### Tasks:

1. **Run black formatter**
   ```bash
   black src/ tests/
   ```

2. **Run isort**
   ```bash
   isort src/ tests/
   ```

3. **Run flake8 linter**
   ```bash
   flake8 src/ tests/ --max-line-length=88
   ```

4. **Run mypy type checker**
   ```bash
   mypy src/
   ```

5. **Fix all issues**
   - Address linting errors
   - Fix type hint issues
   - Ensure PEP 8 compliance

6. **Review docstrings**
   - Verify PEP 257 compliance
   - Complete all docstrings
   - Add missing type hints

---

### Phase 14: Documentation
**Priority**: HIGH  
**Estimated Duration**: 3-4 hours

#### Files to Create:

1. **README.md**
   - Package overview
   - Installation instructions
   - Quick start guide
   - Basic usage examples
   - Link to full documentation

2. **docs/api_reference.md**
   - Complete API documentation
   - All classes, functions, parameters
   - Return values, exceptions

3. **docs/mil_std_810h_summary.md**
   - Summary of MIL-STD requirements
   - How package implements each requirement
   - Validation criteria

4. **docs/examples.md**
   - Multiple usage examples
   - Different scenarios
   - Tips and best practices

5. **Comprehensive docstrings**
   - All modules, classes, functions
   - Follow PEP 257
   - Include type hints (PEP 484)
   - Examples in docstrings where helpful

---

### Phase 15: Jupyter Notebook Demonstration
**Priority**: HIGH  
**Estimated Duration**: 3-4 hours

#### File: `notebooks/package_demonstration.ipynb`

**Sections**:

1. **Installation & Setup**
   - Installation instructions
   - Import statements
   - Environment verification

2. **Basic Usage**
   - Load sample data
   - Run simple analysis
   - Display results

3. **Core Features**
   - Noise floor detection demo
   - Time interval identification
   - Crest factor computation
   - Results visualization

4. **Advanced Examples**
   - Custom configuration
   - Batch processing multiple shocks
   - Integration with other tools

5. **Validation Examples**
   - Demonstrate validation functions
   - Show passing and failing cases
   - Interpretation guide

6. **Real-World Use Case**
   - Complete analysis workflow
   - Interpretation of results
   - Report generation

7. **Performance Analysis**
   - Timing benchmarks
   - Memory usage
   - Scalability considerations

8. **Troubleshooting**
   - Common issues and solutions
   - Error message interpretation
   - When to suspect invalid data

**Note**: Include prominent reminder about kernel restart requirements

---

### Phase 16: Example Scripts
**Priority**: MEDIUM  
**Estimated Duration**: 1-2 hours

#### Files to Create:

1. **`examples/basic_usage.py`**
   - Simple command-line example
   - Load data, analyze, print results

2. **`examples/batch_processing.py`**
   - Process multiple files
   - Generate summary report

3. **`examples/custom_configuration.py`**
   - Demonstrate configuration options
   - Show parameter sensitivity

4. **`examples/visualization_demo.py`**
   - Create all plot types
   - Save figures to files

---

### Phase 17: Package Distribution Preparation
**Priority**: MEDIUM  
**Estimated Duration**: 1-2 hours

#### Tasks:

1. **Finalize setup.py**
   - Complete metadata
   - List all dependencies
   - Define entry points if needed

2. **Create LICENSE file**
   - MIT License with appropriate year/author

3. **Create MANIFEST.in**
   - Include necessary non-Python files

4. **Test installation**
   ```bash
   pip install -e .
   python -c "import shock_pulse_analysis; print(shock_pulse_analysis.__version__)"
   ```

5. **Build distribution**
   ```bash
   python setup.py sdist bdist_wheel
   ```

6. **Test in clean environment**
   - Create new venv
   - Install from wheel
   - Run basic tests

---

## 5. Testing Strategy Details

### 5.1 Test Data Requirements

**Synthetic Test Signals**:
1. **Clean simple shock**
   - Known T_pre, T_e, T_E, T_post
   - Exponential decay
   - Controlled noise floor

2. **Shock with noise**
   - SNR = 20 dB, 40 dB, 60 dB
   - Test robustness

3. **Complex shock**
   - Multiple events
   - Should be detected as non-simple

4. **Edge cases**
   - Clipped signal
   - Missing data (NaN)
   - Very short shock
   - Very long shock

**Real Test Data** (if available):
- Example from MIL-STD Figure 516.8A-3
- Sample shock measurements from field tests

### 5.2 Test Coverage Goals

- **Line coverage**: ≥90%
- **Branch coverage**: ≥85%
- **Function coverage**: 100% (all public functions tested)

### 5.3 Test Organization

- Each module has corresponding test file
- Test names follow convention: `test_<function>_<scenario>`
- Use `setUp()` for common test fixtures
- Use `tearDown()` for cleanup
- Mock external dependencies where appropriate

---

## 6. Dependencies

### 6.1 Production Dependencies (`requirements.txt`)
```
numpy>=1.20.0
scipy>=1.7.0
pandas>=1.3.0
matplotlib>=3.4.0
```

### 6.2 Development Dependencies (`requirements-dev.txt`)
```
black>=22.0.0
flake8>=4.0.0
mypy>=0.950
isort>=5.10.0
coverage>=6.0
pytest>=7.0.0
jupyter>=1.0.0
notebook>=6.4.0
```

---

## 7. Configuration Management

### 7.1 Default Configuration

```python
DEFAULT_CONFIG = {
    'noise_floor': {
        'method': 'rms',
        'window_size': None,  # Auto-determine
    },
    'time_intervals': {
        'threshold_multiplier': 4.0,  # Conservative (4-6σ)
        'decay_db': -20,
        'default_crest_factor': 3.0,
        'post_tolerance': 1.5,
    },
    'validation': {
        'min_snr_db': 20.0,
        'require_velocity_validation': True,
        'require_displacement_validation': False,
    },
    'plotting': {
        'dpi': 100,
        'figsize': (12, 8),
    }
}
```

### 7.2 User Configuration

- Support config file (JSON/YAML)
- Support kwargs override
- Validate configuration values

---

## 8. Error Handling Strategy

### 8.1 Exception Hierarchy

```python
class ShockAnalysisError(Exception):
    """Base exception for shock-pulse-analysis package"""
    pass

class InvalidSignalError(ShockAnalysisError):
    """Signal validation failed"""
    pass

class InsufficientDataError(ShockAnalysisError):
    """Not enough data points for analysis"""
    pass

class ConfigurationError(ShockAnalysisError):
    """Invalid configuration parameters"""
    pass
```

### 8.2 Error Messages

- Clear, actionable messages
- Include expected vs. actual values
- Suggest remediation steps

---

## 9. Performance Considerations

### 9.1 Optimization Targets

- Handle signals up to 10 million samples efficiently
- Analysis time < 1 second for typical shock (100k samples)
- Memory usage < 500 MB for large signals

### 9.2 Optimization Techniques

- Vectorized numpy operations
- Avoid unnecessary copies
- Use views where possible
- Profile before optimizing

---

## 10. Validation Checklist

Before marking package as complete:

### Code Quality
- [ ] All code passes black formatting
- [ ] All code passes flake8 linting (0 errors)
- [ ] All code passes mypy type checking
- [ ] All imports organized with isort
- [ ] All functions have type hints
- [ ] All modules have docstrings (PEP 257)

### Testing
- [ ] All tests pass (100% success rate)
- [ ] Test coverage ≥90%
- [ ] All public methods have tests
- [ ] Edge cases tested
- [ ] Integration tests pass
- [ ] Tests are deterministic

### Documentation
- [ ] README.md complete
- [ ] API reference complete
- [ ] Examples functional
- [ ] MIL-STD summary documented
- [ ] All docstrings complete
- [ ] Installation instructions verified

### Package Structure
- [ ] Standard directory structure followed
- [ ] .gitignore comprehensive
- [ ] Virtual environment documented
- [ ] requirements.txt complete
- [ ] requirements-dev.txt complete
- [ ] setup.py functional
- [ ] pyproject.toml configured

### Notebook
- [ ] Demonstration notebook complete
- [ ] All cells execute without errors
- [ ] Kernel restart instructions included
- [ ] Output generated correctly
- [ ] Examples cover all features

### Git & Version Control
- [ ] Repository initialized
- [ ] Initial commit made
- [ ] .gitignore working correctly
- [ ] Commit messages follow conventions
- [ ] No sensitive data in repo

### Functionality
- [ ] Noise floor detection working
- [ ] T_pre identification working
- [ ] T_e identification working
- [ ] T_E identification working
- [ ] T_post identification working
- [ ] Instantaneous RMS working
- [ ] Crest factor computation working
- [ ] Validation functions working
- [ ] Data I/O working
- [ ] Plotting functions working
- [ ] Main API working end-to-end

### Performance
- [ ] Acceptable speed on typical data
- [ ] Memory usage reasonable
- [ ] No obvious bottlenecks

### Pre-Commit Actions (for each code change)
- [ ] Restart Jupyter kernel
- [ ] Re-execute all notebook cells
- [ ] Run all tests
- [ ] Run black formatter
- [ ] Run flake8 linter
- [ ] Verify no errors
- [ ] Consider atomic commit

---

## 11. Implementation Timeline

**Total Estimated Time**: 35-50 hours

| Phase | Description | Duration | Priority |
|-------|-------------|----------|----------|
| 1 | Project Setup | 1-2h | CRITICAL |
| 2 | Noise Floor Detection | 3-4h | HIGH |
| 3 | Instantaneous RMS | 2-3h | HIGH |
| 4 | Crest Factor | 2-3h | HIGH |
| 5 | Time Intervals | 4-6h | CRITICAL |
| 6 | Validators | 3-4h | MEDIUM |
| 7 | Signal Processing Utils | 2-3h | MEDIUM |
| 8 | Data I/O Utils | 2-3h | MEDIUM |
| 9 | Plotting Utils | 2-3h | LOW |
| 10 | Main API | 3-4h | CRITICAL |
| 11 | Documentation | 3-4h | HIGH |
| 12 | Jupyter Notebook | 3-4h | HIGH |
| 13 | Testing & Coverage | 2-3h | CRITICAL |
| 14 | Code Quality | 1-2h | HIGH |
| 15 | Examples | 1-2h | MEDIUM |
| 16 | Distribution Prep | 1-2h | MEDIUM |

---

## 12. Key Technical Algorithms

### 12.1 Noise Floor Detection Algorithm

```python
# Pseudocode
def detect_noise_floor(signal, method='rms'):
    # Take first N% of signal as candidate noise region
    noise_candidate = signal[0:int(0.1*len(signal))]
    
    if method == 'rms':
        noise_level = sqrt(mean(noise_candidate**2))
    elif method == 'std':
        noise_level = std(noise_candidate)
    elif method == 'percentile':
        noise_level = percentile(abs(noise_candidate), 95)
    
    return noise_level
```

### 12.2 T_E Identification Algorithm

```python
# Pseudocode
def identify_t_E(signal, t_pre_idx, t_e_idx, CF=3.0):
    # Extract shock segment
    shock = signal[t_pre_idx:t_e_idx]
    
    # Compute peak
    peak = max(abs(shock))
    
    # Compute threshold
    threshold = peak / CF
    
    # Find first and last samples exceeding threshold
    exceeds = abs(shock) > threshold
    indices = where(exceeds)[0]
    
    if len(indices) == 0:
        raise ValueError("No samples exceed threshold")
    
    start_idx = indices[0] + t_pre_idx
    end_idx = indices[-1] + t_pre_idx
    
    T_E = (end_idx - start_idx) / sample_rate
    
    return T_E, start_idx, end_idx
```

### 12.3 Velocity Validation Algorithm

```python
# Pseudocode
def validate_velocity(velocity, tolerance=0.1):
    # Check near-zero at ends
    start_ok = abs(velocity[0]) < tolerance * max(abs(velocity))
    end_ok = abs(velocity[-1]) < tolerance * max(abs(velocity))
    
    # Check oscillatory behavior (multiple zero crossings)
    zero_crossings = count_zero_crossings(velocity)
    oscillatory = zero_crossings >= 3
    
    return start_ok and end_ok and oscillatory
```

---

## 13. Risk Mitigation

### 13.1 Identified Risks

1. **Risk**: Real-world signals more complex than synthetic test data
   - **Mitigation**: Test with diverse real data, robust validation

2. **Risk**: Parameter sensitivity (thresholds, CF, etc.)
   - **Mitigation**: Provide configuration flexibility, document sensitivity

3. **Risk**: Edge cases not covered by tests
   - **Mitigation**: Comprehensive edge case testing, user feedback loop

4. **Risk**: Performance issues with very large signals
   - **Mitigation**: Profile early, optimize bottlenecks, chunked processing if needed

5. **Risk**: Incompatibility with user data formats
   - **Mitigation**: Flexible I/O, clear error messages, examples for various formats

---

## 14. Future Enhancements (Post v0.1.0)

1. **SRS Computation** (per MIL-STD Annex A §1.4)
   - Maximax acceleration SRS
   - Pseudo-velocity SRS
   - Four-coordinate plotting

2. **ESD Analysis** (per MIL-STD Annex A §1.5)
   - Energy Spectral Density computation
   - Transfer function estimation

3. **Complex Shock Handling** (per MIL-STD Annex B §2)
   - Decomposition into simple shocks
   - Multi-event detection

4. **Statistical Summary** (per MIL-STD Annex A §1.7)
   - Ensemble processing
   - Confidence intervals
   - Normal tolerance limits

5. **GUI Application**
   - Interactive analysis
   - Parameter tuning
   - Report generation

6. **Command-Line Interface**
   - Batch processing
   - Scripting support

---

## 15. Success Criteria

The package implementation will be considered successful when:

1. ✅ All time intervals (T_pre, T_e, T_E, T_post) correctly identified for synthetic test data
2. ✅ Validation functions correctly detect invalid signals
3. ✅ Test coverage ≥90%
4. ✅ All code quality checks pass (black, flake8, mypy)
5. ✅ Documentation complete and examples functional
6. ✅ Demonstration notebook runs without errors
7. ✅ Package installable via pip
8. ✅ Results interpretable by shock analysts
9. ✅ Performance acceptable for typical use cases
10. ✅ User can successfully analyze a shock pulse from raw data to results

---

## 16. References

1. **MIL-STD-810H Change 1, Method 516.8 Annex A and B** - Technical requirements for shock pulse analysis
2. **PEP 8** - Style Guide for Python Code
3. **PEP 257** - Docstring Conventions
4. **PEP 484** - Type Hints
5. **Python Packaging Guide** - https://packaging.python.org/

---

## 17. Contact and Support

**Package Author**: [To be filled]  
**Email**: [To be filled]  
**Repository**: [To be filled]  
**Issue Tracker**: [To be filled]

---

*This implementation plan is a living document and will be updated as development progresses.*

**Document Version**: 1.0  
**Last Updated**: 2025-12-31  
**Status**: Ready for Implementation
