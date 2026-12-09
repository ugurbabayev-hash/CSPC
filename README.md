# CSPC - Computer Science for Physics and Chemistry

Five practicals exploring scientific computing with Python, from radioactive decay simulations to earthquake signal analysis.

| Practical | Topic |
|---|---|
| [PW1](#pw1-radioactive-decay) | Simulation and reproducible computing |
| [PW2](#pw2-numerical-methods) | Numerical differentiation, integration and optimization |
| [PW3](#pw3-statistical-inference) | Distributions, hypothesis testing and confounding |
| [PW4](#pw4-machine-learning) | Regression, classification, PCA and clustering |
| [PW5](#pw5-seismic-signal-analysis) | Signal processing and earthquake analysis |

## PW1 Radioactive Decay

### Lab A - Simulation and Testing

Radioactive decay was simulated using standard Python loops and NumPy. The project includes a Conda environment, Git version control and automated tests with pytest.

| Method | Execution time |
|---|---:|
| Python loop | 1.8702 s |
| NumPy | 0.0002 s |

The measured speed-up was 11548.36x. All unit tests passed successfully.

### Lab B - Observed and Analytical Decay

The observed radioactive counts follow an exponential decay curve. Snakemake tracks changes in the input dataset and plotting script, rebuilding the figure only when necessary.

[Decay figure](PW1/Lab%20B/figure.png)

## PW2 Numerical Methods

### Lab A - Motion from Tracking Data

Numerical differentiation of position measurements gives a mean acceleration of approximately -8.58 m/s². Differentiation amplifies measurement noise, producing an acceleration standard deviation of 28.72 m/s².

Integrating the acceleration twice recovers the original position with a maximum difference of approximately 0.78 m.

The bonus exercise calculates velocity and speed from a two-dimensional trajectory.

### Lab B - Optimization in Chemistry

Gradient descent, Newton's method and SLSQP all converge to x = 3 for the convex function. For the non-convex function, the result depends on the starting point and optimization method.

| Starting point | Gradient descent | Newton | SLSQP |
|---|---:|---:|---:|
| 0.0 | -1.3009 | 0.1699 | -1.3009 |
| 2.0 | 1.1309 | 1.1309 | -1.3006 |

- **Reaction kinetics:** The fitted reaction rate is k ≈ 0.2618 s⁻¹. [Kinetics figure](PW2/Lab%20B/kinetics.png)
- **Chemical equilibrium:** The equilibrium extent is 0.6638 mol, leaving 0.3362 mol each of H₂ and I₂ and producing 1.3277 mol of HI. [Equilibrium figure](PW2/Lab%20B/equilibrium.png)
- **Titration:** The equivalence point occurs at 50.0 mL. [Titration figure](PW2/Lab%20B/titration.png)

## PW3 Statistical Inference

### Heart Disease Dataset

The Cleveland dataset contains 303 patients. Histograms, Q-Q plots and Shapiro-Wilk tests show that age, cholesterol, resting blood pressure and maximum heart rate are not normally distributed.

Cholesterol has a strong right skew of 1.13, while age shows a smaller negative skew of -0.21.

[Distributions](PW3/heart_distributions.png) | [Q-Q plots](PW3/heart_qq.png)

The Mann-Whitney U test shows a significant difference in maximum heart rate between patients with and without heart disease (U = 5806, p = 1.9e-13).

| Group | Patients | Mean heart rate (bpm) | 95% CI |
|---|---:|---:|---|
| Disease | 139 | 139.3 | [135.5, 143.0] |
| Healthy | 164 | 158.4 | [155.4, 161.3] |

Pearson and Spearman correlations between age and maximum heart rate are both approximately -0.39, indicating a moderate negative relationship.

[Heart rate comparison](PW3/heart_thalach_means.png) | [Age and heart rate](PW3/heart_age_thalach.png)

### Chemical Exposure and Confounding

Cadmium initially shows a stronger correlation with malignancy than benzene. However, controlling for pollution substantially changes the results.

| Analysis | Benzene | Cadmium |
|---|---:|---:|
| Initial correlation | 0.38 | 0.88 |
| Similar pollution levels | 0.66 | -0.04 |
| Partial correlation | 0.75 | 0.01 |

Pollution explains the apparent association between cadmium and malignancy. Benzene retains a strong positive association after adjustment. This demonstrates why correlation alone cannot establish causation.

[Chemical exposure analysis](PW3/chemicals_confounding.png)

### Bonus - Entropy

| Variable | Entropy |
|---|---:|
| Target | 0.995 bits |
| Sex | 0.905 bits |

The target variable is more balanced and therefore less predictable.

## PW4 Machine Learning

### Session A - Concrete Compressive Strength

After removing 25 duplicates, the dataset contains 1005 samples. Polynomial regression improves prediction accuracy compared with linear regression, while degree 4 produces severe overfitting.

| Regression model | R² | RMSE (MPa) |
|---|---:|---:|
| Linear | 0.5802 | 11.19 |
| Polynomial degree 3 | 0.8813 | 5.95 |

The KNN classifier achieves 83.58% accuracy with K = 7 after feature scaling, compared with 82.09% without scaling.

The decision tree achieves 84.58% accuracy and an F1 score of 0.7891 at depth 5.

Increasing the classification threshold from 0.5 to 0.9 reduces false positives from 15 to 1. Physics-based feature engineering improves linear regression R² to 0.8064.

[Regression results](PW4/results/A5_polynomial.csv) | [Residual analysis](PW4/figures/A4_residuals.png) | [Classification results](PW4/results/A_metrics.csv)

### Session B - PCA and K-Means Clustering

The wine dataset contains 178 samples and 13 chemical features. The first two standardized principal components explain 55.41% of the variance, while eight components are required to reach 90%.

The elbow method identifies three clusters with sizes of 65, 51 and 62.

| Method | Cluster purity |
|---|---:|
| Unscaled features | 70.22% |
| Scaled features | 96.63% |
| PCA with 2 components | 96.63% |

Supervised KNN achieves 93.33% accuracy both with and without PCA.

Snakemake dependency tests were successful. Changing parameters in Session A did not rerun Session B.

[Elbow method](PW4/figures/B4_elbow.png) | [Wine clusters](PW4/figures/B5_clusters.png)

## PW5 Seismic Signal Analysis

### Signal Processing

The seismograms record ground velocity in three directions at 100 Hz. P-waves arrive first and are visible on the vertical channel, followed by stronger S-waves on the horizontal channels.

FFT analysis identifies a dominant background frequency of 0.15 Hz. The symmetric spectrum results from the real-valued input signal. Inverse FFT successfully reconstructs the original signal.

A 0.5–10 Hz band-pass filter reduces background vibrations and high-frequency noise. A 0.5 s moving-average envelope provides better arrival detection than shorter or longer windows.

P-wave and S-wave arrivals are detected using 5% and 10% envelope thresholds. Using the horizontal envelope maximum instead of the S-wave onset would overestimate the distance by approximately 68 km.

The spectrogram shows higher frequencies during the P-wave arrival and lower frequencies during later seismic waves.

### Earthquake Results

| Parameter | Event A | Event B |
|---|---:|---:|
| P arrival (s) | 108.42 | 84.25 |
| S arrival (s) | 144.08 | 102.43 |
| Distance (km) | 306.13 | 156.07 |
| Origin time (s) | 59.04 | 59.08 |
| PGV (cm/s) | 1.5105 | 0.5711 |
| Magnitude | 6.66 | 5.36 |

Event B is closer to the station, while Event A has a greater magnitude.

A one-second uncertainty in the S-wave arrival produces a distance uncertainty of ±8.58 km. The magnitude calculation accounts for distance because seismic amplitude decreases during propagation. According to the given formula, one magnitude unit corresponds to approximately 3.55 times greater PGV at the same distance.

### Figures and Results

- [Original seismogram](PW5/figures/S1_record.png)
- [Background vibrations](PW5/figures/S1_quiet.png)
- [FFT analysis](PW5/figures/S2_fft.png)
- [Frequency spectrum](PW5/figures/S2_spectrum.png)
- [Band-pass filtering](PW5/figures/S3_filter.png)
- [Signal envelopes](PW5/figures/S4_envelopes.png)
- [Envelope window comparison](PW5/figures/S4_windows.png)
- [P-wave and S-wave arrivals](PW5/figures/S5_arrivals.png)
- [Horizontal envelope maximum](PW5/figures/S5_peak.png)
- [Spectrogram](PW5/figures/S7_spectrogram.png)
- [Earthquake results](PW5/results/events.csv)
- [Analysis report](PW5/results/report.txt)

### Reproducibility

The Snakemake workflow automatically processes both seismograms and generates the event report.

| Dependency test | Result |
|---|---|
| Delete results | Full rebuild |
| Repeat without changes | No recalculation |
| Modify report.py | Report rebuilt |
| Modify analyse.py | Analysis and report rebuilt |

All four dependency tests were successful. The original filter settings were restored after testing.

## Environment

All practicals were developed using Python in the Conda environment `cspc`.

Main packages: NumPy, pandas, SciPy, Matplotlib, scikit-learn, pytest and Snakemake.