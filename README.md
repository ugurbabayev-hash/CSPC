# CSPC - Computer Science for Physics and Chemistry

My coursework repository. Each practical is under PW<n>/Lab <X>/.

## Setup

Create the environment for a given lab:

conda env create -f PW<n>/Lab\ <X>/environment.yml
conda activate cspc

---

## PW1 - Lab A: Reproducible Foundations

**What I built:**
- Set up the CSPC repository structure, Conda environment, Git version control, unit tests with pytest, and a NumPy speed benchmark.

**Speed comparison (loop vs NumPy):**
- loop : 1.8702 s
- numpy : 0.0002 s
- speed-up: 11548.36 x faster

**Tests:** all passing? yes

**Conclusion:**
- NumPy code is much faster than standard Python loops for simulations.
- Automated tests with pytest help verify that the code works correctly without manual checks.
- Setting up Conda and Git makes the project clean, reliable, and easy to run anywhere.

## PW1 --- Lab B

- **Data Findings:** The dataset records radioactive counts dropping exponentially over time.
- **Analytical Match:** The scatter plot of observed data matches the smooth analytical decay curve ($N_0 e^{-\lambda t}$) closely across the entire time range.
- **Snakemake Pipeline:** The Snakemake workflow tracks file dependencies (`decay_observed.csv` and `plot.py`) to automatically rebuild `figure.png` whenever inputs change, preventing unnecessary recalculations.

## PW2 - Lab A: Motion from Tracking Data

- **Measured Mean Acceleration:** ~ -8.58 m/s² (close to Earth's gravity).
- **The Noise Problem:** Taking the derivative of position data amplifies tiny measurement errors. Even though the position curve looks smooth, the calculated acceleration swings wildly (std dev: 28.72).
- **Integration Result:** Integrating the noisy acceleration back up suppresses the noise. The recovered position matches the original data almost perfectly (max difference: ~0.78 m).
- **Bonus (2D Trajectory):** Successfully tracked 2D movement from `trajectory.csv`, calculated velocity for both $x$ and $y$ coordinates, and plotted the overall speed over time.

## PW2 --- Lab B: Optimization in Chemistry

Part 2: Method Comparison
- Convex f(x): GD, Newton, and SLSQP all converged to x = 3.0000.
- Non-Convex g(x):
  - x0 = 0.0: GD & SLSQP found global min (x ≈ -1.3009); Newton hit local max (x ≈ 0.1699).
  - x0 = 2.0: GD & Newton hit local min (x ≈ 1.1309); SLSQP found global min (x ≈ -1.3006).

Part 3: Reaction Rate Fitting
- Fitted k ≈ 0.2618 s^-1 (Saved: PW2/Lab B/kinetics.png).

Part 4: Chemical Equilibrium
- x ≈ 0.6638 mol (nH2 = nI2 ≈ 0.3362 mol, nHI ≈ 1.3277 mol).
- Both Newton and SLSQP yielded identical results (Saved: PW2/Lab B/equilibrium.png).

Part 5: Titration Equivalence Point
- Equivalence point: V_eq = 50.0 mL (Saved: PW2/Lab B/titration.png).

## PW3 – Data, Distributions, Testing, Causation

Scripts: `PW3/heart.py`, `PW3/chemicals.py`. Heart data: Cleveland Heart Disease (UCI / Kaggle), https://archive.ics.uci.edu/ml/datasets/Heart+Disease

### Heart disease (303 patients)

**Distributions** (`PW3/heart_distributions.png`): `age` is roughly bell-shaped, centred around 55-60. `chol` is right-skewed with an outlier near 560. `trestbps` is right-skewed, peaking at 120-140. `thalach` is left-skewed, with a tail of low values.

**Normality** (histogram, Q-Q plot `PW3/heart_qq.png`, Shapiro-Wilk, skewness): all four variables are **not normal** (Shapiro p < 0.01). `age` is only slightly off (skew −0.21), while `chol` (skew 1.13, outlier) and the others deviate clearly. Shapiro-Wilk is very sensitive with n = 303, so I confirmed with the Q-Q plots.

**Heart rate, disease vs healthy:** since `thalach` is not normal, I used the **Mann-Whitney U test**. U = 5806, **p = 1.9e-13**, so the groups differ significantly: patients with heart disease reach a lower maximum heart rate (a Welch t-test gives the same conclusion).

| Group | n | Mean thalach (bpm) | 95% CI |
|---|---|---|---|
| Disease | 139 | 139.3 | [135.5, 143.0] |
| Healthy | 164 | 158.4 | [155.4, 161.3] |

The intervals do not overlap (`PW3/heart_thalach_means.png`), which agrees with the test.

**Age vs thalach** (`PW3/heart_age_thalach.png`): Pearson r = −0.39, Spearman ρ = −0.39. Older patients tend to reach a lower maximum heart rate. The relationship is moderate, and age explains only about 15% of the variation.

**Bonus, entropy:** `target` is 54% / 46%, so H = 0.995 bits (maximum 1). It is almost perfectly balanced and about as hard to guess as a coin flip. `sex` (68% / 32%) has H = 0.905 bits and is easier to guess.

### Chemical-exposure mystery (`PW3/chemicals_confounding.png`)

**Naive analysis:** correlation with malignancy is r = 0.88 for **cadmium** and r = 0.38 for benzene. At face value, cadmium looks like the cause.

**Accounting for pollution:** cadmium is almost the same variable as `pollution_index` (r = 0.98), and pollution is strongly linked to malignancy (r = 0.90). Benzene is nearly unrelated to pollution (r = 0.05).
- Restricting to patients with similar pollution (50 ± 5, n = 94): benzene r = 0.66, cadmium r = −0.04.
- Partial correlation (pollution regressed out): benzene r = 0.75, cadmium r = 0.01 (p = 0.69).

**Conclusion:** **benzene is the real cause of malignancy.** Cadmium only looked guilty because it rises with pollution, which is the true driver. Once pollution is held fixed, cadmium's association disappears and benzene's stays strong. This is correlation versus causation: the confounder created a false association. The data are synthetic, so the causal claim rests on how the dataset was built.

## PW4 – Machine Learning

### Session A – Concrete Compressive Strength

- **Data Preparation:** Removed 25 duplicates from 1030 samples, leaving 1005 samples with no missing values.
- **Linear Regression:** Test R² = 0.5802, RMSE = 11.19 MPa.
- **Residual Analysis:** The residual plot shows a nonlinear relationship between curing age and concrete strength.
- **Polynomial Regression:** Degree 3 performed best (R² = 0.8813, RMSE = 5.95 MPa). Degree 4 showed severe overfitting.
- **KNN:** K = 7 achieved 83.58% accuracy after scaling, compared to 82.09% without scaling.
- **Decision Tree:** Selected depth = 5, with 84.58% accuracy and F1 = 0.7891.
- **Safety:** Increasing the classification threshold from 0.5 to 0.9 reduced false positives from 15 to 1.
- **Feature Importance:** Cement and age were among the most important features.
- **Bonus:** Logarithmic age and water-to-binder ratio improved linear regression R² to 0.8064.

### Session B – PCA and K-Means Clustering

- **Dataset:** 178 wine samples with 13 chemical features.
- **PCA:** The first two standardized principal components explained 55.41% of variance. Eight components were needed to reach 90%.
- **K-Means:** The elbow method indicated K = 3, with cluster sizes of 65, 51 and 62.

| Method | Cluster Purity |
|---|---:|
| Unscaled features | 70.22% |
| Scaled features | 96.63% |
| PCA (2 components) | 96.63% |

- **Bonus:** Supervised KNN achieved 93.33% accuracy both with and without PCA.
- **Snakemake:** Full rebuild and dependency tests were successful. Changing K in Session A did not rerun Session B.

**Results and figures:**
- [Polynomial regression](PW4/results/A5_polynomial.csv)
- [Residual plot](PW4/figures/A4_residuals.png)
- [Classification metrics](PW4/results/A_metrics.csv)
- [Elbow method](PW4/figures/B4_elbow.png)
- [Wine clusters](PW4/figures/B5_clusters.png)

**Conclusion:** Feature scaling, appropriate model complexity and physics-based feature engineering improve machine learning performance. Snakemake makes the workflow reproducible.

**Run the workflow:**

    cd PW4
    snakemake --cores 1