# Biostat707_Group_Project
The Repository for the 707 Project

# Project Goals:
## Project Overview & Predictive Objective
* Predict whether tomorrow’s PM2.5 levels will exceed a predefined health threshold (i.e., 75 µg/m³) by modeling hourly pollutant and weather readings from a fixed 24- or 48-hour observation window.
* Forecast Setup: Predictions are made at 23:00 on day *d* for day *d + 1* using only prior pollutant, meteorological, calendar, and sensor-availability summaries from a fixed **24-hour** or **48-hour** lookback window
* Evaluate and quantify the optimistic performance bias caused by temporal leakage by actively comparing naive random cross-validation results against a strict temporal validation design.

## Dataset Characteristics
* Source: The Beijing Multi-Site Air Quality dataset, sourced from the UCI Machine Learning Repository.
* Structure: Multivariate, time-series data comprising 420,768 total instances. Feature types consist of real and integer values.
* Variables: The data includes 6 main air pollutants and 6 relevant meteorological variables.
* Collection Sites: Hourly data was collected from 12 nationally-controlled air-quality monitoring sites across Beijing. The pollutant readings were supplied by the Beijing Municipal Environmental Monitoring Center and matched with meteorological data from the nearest weather stations.

## Validation & Leakage Prevention Strategy
Because daily PM2.5 is autocorrelated across multi-day weather fronts and strongly correlated across Beijing’s 12 stations on the same day, we evaluate all candidate models on the 2013–2015 training set using a three-tier cross-validation ladder:

1. **Naive Stratified Random 5-Fold CV (Leaking Benchmark):** Randomly assigns individual station-day rows (20% per fold) across all dates and stations, stratified only by the binary exceedance outcome. Intentionally permits adjacent-day and same-day spatial leakage to measure optimistic bias.
2. **Blocked Temporal 6-Fold CV with a ±7-Day Buffer:** Partitions the 3-year training timeline into 6 contiguous ~6-month validation blocks across all 12 stations simultaneously. A ±7-day buffer adjacent to each validation block is dropped from training (82–168 station-days per fold), eliminating same-day spatial leakage and short-term weather autocorrelation.
3. **Spatio-Temporal Leave-One-Site-Out (LOSO) 12-Fold CV:** Loops across all 12 stations, training strictly on the other 11 stations during earlier season-years (2013–2014) and validating on the held-out 12th station in season-year 2015. Combines unseen-site transfer with a forward temporal split to avoid same-day regional weather leakage (measuring within-Beijing site transfer rather than cross-city transfer).

All preprocessing—including station-median imputation and feature standardization—is fit strictly inside each training fold and applied to validation rows without leakage.

## Modeling, Comparison & Final Model Selection

We compared two model families across both observation windows (24h and 48h) against a **Persistence Baseline** (predicting tomorrow’s exceedance from today’s exceedance flag):

* **Model 1 — Elastic Net Logistic Regression:** Regularized linear classifier with mixing parameter ($\alpha$) and penalty strength ($\lambda$) tuned via nested 5-fold temporal inner CV.
* **Model 2 — Gradient Boosted Trees (XGBoost):** Non-linear tree ensemble with tree depth and early-stopping boosting rounds (`nrounds`) tuned via nested 5-fold temporal inner CV.

### Out-of-Fold Performance Summary (24-Hour Window, 2013–2015 Training Set)

| Validation Design | Persistence AUROC | Elastic Net (24h) AUROC | XGBoost (24h) AUROC | Paired ΔAUROC (XGB − ENet, 95% CI)* | Paired ΔBrier (XGB − ENet, 95% CI)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Naive Random 5-Fold CV** | 0.686 ± 0.004 | 0.879 ± 0.005 | 0.908 ± 0.007 | +0.0293 (+0.0237, +0.0353) | −0.0187 (−0.0224, −0.0153) |
| **2. Blocked Temporal 6-Fold (±7d Gap)** | 0.684 ± 0.048 | 0.874 ± 0.025 | 0.875 ± 0.030 | +0.0042 (−0.0022, +0.0112) | −0.0046 (−0.0087, −0.0009) |
| **3. Spatio-Temporal LOSO 12-Fold** | 0.722 ± 0.018 | 0.891 ± 0.010 | 0.904 ± 0.010 | +0.0135 (+0.0049, +0.0215) | −0.0133 (−0.0181, −0.0087) |

*\*95% percentile CIs from a paired 14-day block bootstrap ($B = 2,000$ resamples) on pooled out-of-fold predictions, keeping all 12 stations and consecutive days within each 2-week block together. Positive ΔAUROC and negative ΔBrier favor XGBoost.*

### Key Findings & Selected Model

* **24-Hour Window Outperforms 48-Hour Window:** Across every validation design and both model classes, 24-hour features beat 48-hour features on AUROC, log loss, and Brier score (e.g., Blocked Temporal AUROC: `0.874` vs. `0.867` for Elastic Net; `0.875` vs. `0.869` for XGBoost), indicating that averaging over 48 hours dilutes recent atmospheric shifts.
* **Leakage Distorts Both Mean Performance and Uncertainty:** Naive Random CV inflated XGBoost’s AUROC lead to `+0.029` by letting deeper trees (`median depth = 4`) memorize leaked neighbors, and understated temporal AUROC standard deviation four- to fivefold (`±0.005–0.007` vs. `±0.025–0.030` in Blocked Temporal CV). Under stricter validation, XGBoost simplified to shallow `depth = 2` trees across both Blocked Temporal and LOSO designs.
* **Final Model Choice — 24-Hour Elastic Net (`output/final_model.rds`):** Across the full 2013–2015 timeline (Blocked Temporal CV), both 24-hour models tied in discrimination (`0.8744` vs. `0.8749`; paired ΔAUROC 95% CI includes zero) and Elastic Net outperformed XGBoost in 4 of the 6 temporal blocks. Although XGBoost achieved a modest Brier reduction (`−0.0046`) and stronger single-year 2015 LOSO transfer (`+0.0135` AUROC), we selected the **24-hour Elastic Net** for parsimony, stability, and direct interpretability, refitting it once on the complete 2013–2015 training set.
* **Stable Core Drivers:** Out of 40 candidate terms, Elastic Net pruned 22 to zero in the full refit and retained a compact core of **8 predictors in 100% of folds across all three designs**: the 23:00 PM2.5 reading (standardized `OR = 5.36`), 24-hour mean southerly wind component (`OR = 1.75`), minimum barometric pressure (`OR = 1.62`), peak and mean ozone (`OR = 1.33`, `1.22`), peak wind speed (`OR = 0.82`), cumulative rainfall (`OR = 0.97`), and calendar month (`OR = 0.97`).

---

## Final Held-Out Model Evaluation (2016–2017)

The locked 24-hour Elastic Net model was evaluated on 4,251 station-days with target dates from March 1, 2016 through February 28, 2017 (1,649 exceedances; 38.8%). Imputation and scaling parameters were taken from the training refit; no model tuning or recalibration was performed on the test set.

| Metric | Estimate | 95% CI |
|---|---:|---:|
| AUROC | 0.868 | (0.843, 0.892) |
| Brier score | 0.145 | (0.131, 0.159) |
| Log loss | 0.445 | (0.405, 0.483) |
| Calibration intercept | −0.026 | (−0.311, 0.230) |
| Calibration slope | 1.012 | (0.852, 1.217) |
| ΔAUROC (model − persistence) | +0.195 | (0.162, 0.231) |
| ΔBrier (model − persistence) | −0.166 | (−0.194, −0.139) |

95% percentile CIs use 2,000 resamples of nonoverlapping 14-day calendar blocks, keeping all stations together and retaining the final partial block. Paired baseline comparisons use the 4,170 station-days with available persistence predictions (persistence AUROC 0.673; Brier score 0.311). Uncertainty is conditional on the fitted model.

### Cross-Validation versus Held-Out Performance

| Validation design | Pooled AUROC | Brier score | Log loss | Calibration intercept | Calibration slope |
|---|---:|---:|---:|---:|---:|
| Random 5-fold | 0.879 | 0.140 | 0.440 | 0.000 | 1.067 |
| Blocked temporal 6-fold | 0.873 | 0.144 | 0.452 | −0.018 | 1.059 |
| Spatio-temporal LOSO | 0.890 | 0.132 | 0.424 | −0.406 | 1.222 |
| Held-out test | 0.868 | 0.145 | 0.445 | −0.026 | 1.012 |

These CV metrics are calculated from pooled out-of-fold predictions, rather than averaging fold-specific metrics as in the earlier summary. Blocked temporal CV reduced observed AUROC optimism from 0.0106 to 0.0044 (58.9% reduction) and was closest to held-out performance for four of five metrics. LOSO evaluates a different setting (unseen stations in an earlier year), so its difference from test performance should not be interpreted solely as validation bias.

### Subgroup Performance & Confident Misclassifications

* Station-level AUROC ranged from 0.849 to 0.891; seasonal AUROC ranged from 0.839 (spring) to 0.896 (autumn). Autumn risk was underestimated by 6.7 percentage points on average. Seasonal prevalence changes between training and test highlight temporal drift.
* Of 1,334 confident predictions (probability ≤ 0.10 or ≥ 0.90), 55 were incorrect (26 false negatives and 29 false positives; 4.1% conditional error rate).
* Winter accounted for 31 of 55 confident errors. Four target dates accounted for 28 errors, illustrating temporal and spatial clustering.
* Changes in exceedance status accounted for 47 of 55 confident errors. Among confident predictions with available prior-day status, error rates were 22.5% during transitions versus 0.7% during persistent conditions.
* Overall discrimination and calibration were strong, but aggregate metrics masked seasonal differences and difficulty predicting abrupt pollution changes. Subgroup and error analyses are exploratory; the single-year, 12-station evaluation limits generalizability. Future work could investigate meteorological forecasts and external validation.

## Data Engineering Challenges
* Missingness: The dataset contains known missing values. The modeling pipeline must address informative missing data resulting from gaps in the monitoring site sensor records.
* Temporal Drift: Manage class imbalance and handle seasonal environmental drift across the longitudinal hourly observations.

# Group Members and Roles (Name, Email)
1. Andreas Tjavaras (andreas.tjavaras@duke.edu):
2. Tim Deng (tim.deng@duke.edu):
3. Joe Stafford (joseph.stafford@duke.edu): 
4. JT Rapp (jt.rapp@duke.edu):

# Tentative Assignment of Roles (subject to change as project advances):
Data Wrangling: Joe, Tim 

Descriptive Analysis: Joe, Tim

Modeling: JT

Modeling Evaluation: Andreas

Project write-up/presentation: Everyone 

# Repository layout

```
scripts/download_data.R              downloads the 12 station CSVs to data/raw/ (gitignored)
scripts/build_features.R             cleans hourly data and builds the station-day modeling table
scripts/impute.R                     fold-safe station-median imputation (fit on training rows only)
scripts/cv_and_preprocess.R          generates CV folds and fold-level preprocessing pipelines
scripts/model1_elastic_net.R         fits nested-CV Elastic Net models (24h & 48h) and full refit*
scripts/model2_xgboost.R             fits nested-CV XGBoost models (24h & 48h)*
scripts/compare_models.R             compiles cross-scheme comparison tables and ROC coordinates
scripts/paired_bootstrap.R           runs B = 2,000 paired 14-day block-bootstrap comparisons
scripts/evaluate_final_model.R       evaluates locked model, compares CV, and generates evaluation outputs
707_finalproj_code.qmd               full analysis report: EDA, cleaning log, CV, modeling, selection & evaluation
data/raw/                            hourly CSVs from UCI (gitignored, ~32 MB)
data/processed/                      station_day_features.csv, cleaning_log.csv, model RDS objects
output/final_model.rds               locked 24-hour Elastic Net model refit on full 2013–2015 training set
output/oof_predictions.csv           out-of-fold predictions for the selected model across CV schemes
output/model_comparison_summary.rds  compiled comparison tables and ROC curve data
output/paired_bootstrap_results.rds  paired 14-day block-bootstrap draws and 95% CIs
output/final_test_predictions.csv    held-out predictions and observed outcomes
output/final_test_performance.csv    held-out performance summary
output/final_test_bootstrap_ci.csv   held-out block-bootstrap confidence intervals
output/final_test_bootstrap_results.rds  held-out bootstrap draws
output/validation_performance_comparison.csv  pooled CV and held-out metrics
output/                             additional evaluation CSVs and 11 evaluation figures
```

To reproduce the full analysis from a fresh clone, install the required R packages and Quarto, then run from the repository root in a terminal:

```bash
# 1. Download raw hourly data and build the station-day modeling table
Rscript scripts/download_data.R
Rscript scripts/build_features.R

# 2. Generate CV folds, fit models, compare schemes, and run paired block bootstrap
Rscript scripts/cv_and_preprocess.R
Rscript scripts/model1_elastic_net.R
Rscript scripts/model2_xgboost.R
Rscript scripts/compare_models.R
Rscript scripts/paired_bootstrap.R

# 3. Render the full report (saves the selected model and runs evaluation)
quarto render 707_finalproj_code.qmd
```

To regenerate only the final evaluation using the existing matching `output/final_model.rds`, `output/oof_predictions.csv`, and processed feature table, run `Rscript scripts/evaluate_final_model.R` from the repository root. The full QMD runs this evaluation by default (`at_refresh_evaluation <- TRUE`).

# Analysis table (`data/processed/station_day_features.csv`)

One row per station and day *d*, 17,035 rows. The prediction is made at the end of day *d* for day *d + 1*.

| Column(s) | Meaning |
|---|---|
| `station`, `date`, `target_date` | station, feature day *d*, outcome day *d + 1* |
| `period`, `season_year`, `season`, `month`, `dow` | train/test flag; March-to-February year of the target day (2013–2016); calendar features |
| `y_pm25_next`, `y_exceed` | mean PM2.5 on day *d + 1*, and whether it is above 75 µg/m³ (the outcome) |
| `PM25_today_mean`, `exceed_today`, `PM25_last` | today's mean and exceedance (persistence baseline), and the 23:00 reading |
| `*_mean_24h`, `*_max_24h`, `*_min_24h`, `RAIN_total_24h`, `wind_u_mean_24h`, `wind_v_mean_24h` | summaries of hours 00–23 of day *d* |
| `*_48h` | the same summaries over days *d − 1* and *d* |
| `n_hours_*`, `n_obs_pm25_*`, `n_outage_*` | hours in the window, hours with PM2.5 observed, hours with all pollutants missing |

Cleaning rules and the number of hourly values each touched are in `data/processed/cleaning_log.csv` and in the qmd.

# Final Analysis Decisions

* **Prediction window.** Both 24 h and 48 h features were compared; the final model uses 24 h features.
* **Train/test split.** Target days before 2016-03-01 are training (three years); target days from 2016-03-01 through 2017-02-28 form the held-out test set.
* **Imputation.** `scripts/impute.R` is fit on training rows and applied to held-out rows; the final evaluation uses the saved training-refit parameters.

# Project Status & Next Steps
## Completed
* Data ingestion, hourly cleaning log, and station-day feature engineering (24h and 48h windows).
* Exploratory data analysis, missingness auditing, and spatio-temporal correlation assessment.
* Leakage-resistant cross-validation framework, nested-CV Elastic Net and XGBoost training, paired 14-day block-bootstrap comparison, and final model lock-in (`output/final_model.rds`).
* Held-out evaluation of the locked model, including discrimination, calibration, persistence comparison, and block-bootstrap confidence intervals.
* Comparison of pooled CV estimates with held-out performance, station and season subgroup evaluation, and confident misclassification analysis.
* Integration of model evaluation, discussion, and limitations into the QMD; successful local rendering of the complete report.

## Remaining
* Final group review and report/presentation synthesis, as needed for submission.

# Data source and license

Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G. License: CC BY 4.0.
