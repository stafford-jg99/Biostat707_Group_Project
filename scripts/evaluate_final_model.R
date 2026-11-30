# Final Model Evaluation: 24h Elastic Net
# BIOSTAT 707 Group Project

library(tidyverse)
library(glmnet)
library(pROC)

# ---- 1. Load and Inspect Final Model ----

final_model <- readRDS("output/final_model.rds")

names(final_model)
names(final_model$tuned)

# Selected feature window
final_model$window

# Selected hyperparameters
final_model$tuned$alpha
final_model$tuned$lambda_min
final_model$tuned$lambda_1se

# Saved preprocessing parameters
head(final_model$scale_params)
head(final_model$imputation)

# Fitted model
class(final_model$tuned$cv_fit)

# Number of model predictors
nrow(final_model$coefs_min)

# Number of retained predictors
sum(final_model$coefs_min$kept)


# ---- 2. Prepare Held-Out Test Data ----

source("scripts/impute.R")

station_day <- read_csv(
  "data/processed/station_day_features.csv",
  show_col_types = FALSE
) |>
  mutate(
    station = factor(station),
    period = factor(period, levels = c("train", "test")),
    season = factor(
      season,
      levels = c("spring", "summer", "autumn", "winter")
    ),
    dow = factor(
      dow,
      levels = c("Mon", "Tue", "Wed", "Thu", 
                 "Fri", "Sat", "Sun")
    )
  ) |>
  arrange(station, date)

test_df <- station_day |>
  filter(period == "test")

# Verify test set
nrow(test_df)
range(test_df$target_date)
table(test_df$y_exceed)
mean(test_df$y_exceed)

# Apply training-derived station medians
test_imp <- impute_station_medians(
  test_df,
  final_model$imputation
)

# Identify retained numeric predictors
scale_params <- final_model$scale_params

keep_num <- scale_params$variable

calendar_cols <- c("season", "month", "dow")

keep_all <- c(calendar_cols, keep_num)

# Create standardized copy
test_scaled <- test_imp

for (i in seq_len(nrow(scale_params))) {
  
  v <- scale_params$variable[i]
  m <- scale_params$mean[i]
  s <- scale_params$sd[i]
  
  test_scaled[[v]] <- (test_imp[[v]] - m) / s
}

# Construct design matrix using original formula structure
rhs_formula <- reformulate(keep_all)

X_test <- model.matrix(
  rhs_formula,
  data = test_scaled
)[, -1, drop = FALSE]

y_test <- as.integer(test_df$y_exceed)

# Dimensions
dim(X_test)

# Missing values
sum(is.na(X_test))

# Infinite values
sum(is.infinite(X_test))

# Expected predictor names from fitted model
expected_terms <- rownames(
  coef(final_model$tuned$cv_fit, s = "lambda.min")
)[-1]

# Verify predictor names and ordering
identical(colnames(X_test), expected_terms)

# Verify outcome alignment
nrow(X_test) == length(y_test)

# Integrity checks
stopifnot(
  nrow(X_test) == nrow(test_df),
  ncol(X_test) == length(expected_terms),
  identical(colnames(X_test), expected_terms),
  all(is.finite(X_test)),
  !anyNA(y_test),
  all(y_test %in% c(0, 1)),
  all(test_df$target_date >= as.Date("2016-03-01"))
)


# ---- 3. Generate Held-Out Test Predictions ----

p_test <- as.numeric(
  predict(
    final_model$tuned$cv_fit,
    newx = X_test,
    s = "lambda.min",
    type = "response"
  )
)

# Inspect predicted probabilities
length(p_test)
summary(p_test)
sd(p_test)
sum(is.na(p_test))

# Verify predictions
stopifnot(
  length(p_test) == nrow(test_df),
  all(is.finite(p_test)),
  all(p_test >= 0 & p_test <= 1)
)

# Compare observed and predicted prevalence
mean(y_test)
mean(p_test)

# Difference: predicted minus observed
mean(p_test) - mean(y_test)


# ---- 4. Construct Final Test Prediction Dataset ----

test_predictions <- test_df |>
  select(
    station,
    date,
    target_date,
    season,
    month,
    y_exceed,
    y_pm25_next,
    exceed_today,
    PM25_today_mean
  ) |>
  mutate(
    y_exceed = as.integer(y_exceed),
    p_enet = p_test,
    p_persist = as.numeric(exceed_today)
  )


# Inspect prediction dataset
dim(test_predictions)
head(test_predictions)

# Count missing values by variable
colSums(is.na(test_predictions))

# Count available persistence predictions
sum(!is.na(test_predictions$p_persist))

# Count unavailable persistence predictions
sum(is.na(test_predictions$p_persist))

# Integrity checks
stopifnot(
  nrow(test_predictions) == nrow(test_df),
  !anyNA(test_predictions$p_enet),
  !anyNA(test_predictions$y_exceed),
  anyDuplicated(
    test_predictions[, c("station", "date")]
  ) == 0L
)


# Save held-out test predictions
dir.create(
  "output",
  recursive = TRUE,
  showWarnings = FALSE
)

write_csv(
  test_predictions,
  "output/final_test_predictions.csv"
)


# ---- 5. Discrimination ----

# Primary AUROC: full held-out test set
roc_enet <- pROC::roc(
  response = test_predictions$y_exceed,
  predictor = test_predictions$p_enet,
  levels = c(0, 1),
  direction = "<",
  quiet = TRUE
)

auc_enet <- as.numeric(pROC::auc(roc_enet))

auc_enet


# ---- 5B. Comparison Against Persistence Baseline ----

# Restrict to observations with both predictions
test_common <- test_predictions |>
  filter(!is.na(p_persist))

nrow(test_common)

# Elastic Net AUROC on common subset
roc_enet_common <- pROC::roc(
  response = test_common$y_exceed,
  predictor = test_common$p_enet,
  levels = c(0, 1),
  direction = "<",
  quiet = TRUE
)

# Persistence AUROC on common subset
roc_persist <- pROC::roc(
  response = test_common$y_exceed,
  predictor = test_common$p_persist,
  levels = c(0, 1),
  direction = "<",
  quiet = TRUE
)

# Extract AUROCs
auc_enet_common <- as.numeric(pROC::auc(roc_enet_common))
auc_persist <- as.numeric(pROC::auc(roc_persist))

# Absolute improvement over persistence
delta_auc <- auc_enet_common - auc_persist

# Summarize results
auc_comparison <- tibble(
  model = c(
    "Elastic Net (full test set)",
    "Elastic Net (common subset)",
    "Persistence (common subset)"
  ),
  n = c(
    nrow(test_predictions),
    nrow(test_common),
    nrow(test_common)
  ),
  AUROC = c(
    auc_enet,
    auc_enet_common,
    auc_persist
  )
)

auc_comparison
delta_auc


# ---- 5C. ROC Curve Visualization ----

roc_plot <- pROC::ggroc(
  list(
    "Elastic Net" = roc_enet_common,
    "Persistence" = roc_persist
  ),
  legacy.axes = TRUE,
  linewidth = 1.1
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "gray60"
  ) +
  scale_color_manual(
    values = c(
      "Elastic Net" = "#0072B2",
      "Persistence" = "#D55E00"
    ),
    labels = c(
      "Elastic Net" = sprintf(
        "Elastic Net (AUROC = %.3f)", auc_enet_common
      ),
      "Persistence" = sprintf(
        "Persistence (AUROC = %.3f)", auc_persist
      )
    )
  ) +
  labs(
    title = "ROC Curves on the Held-Out Test Set",
    subtitle = "March 2016–February 2017 | n = 4,170 station-days",
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Sensitivity)",
    color = NULL
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold")
  )

roc_plot


ggsave(
  filename = "output/final_test_roc.png",
  plot = roc_plot,
  width = 7,
  height = 6,
  dpi = 300
)


# ---- 6A. Brier Score and Log Loss ----

# Define metric functions
brier_score <- function(y, p) {
  mean((y - p)^2)
}

log_loss <- function(y, p, eps = 1e-15) {
  p <- pmin(pmax(p, eps), 1 - eps)
  
  -mean(y * log(p) + (1 - y) * log1p(-p))
}

# Elastic Net: full test set
brier_enet <- brier_score(
  test_predictions$y_exceed,
  test_predictions$p_enet
)

logloss_enet <- log_loss(
  test_predictions$y_exceed,
  test_predictions$p_enet
)

# Elastic Net: common subset
brier_enet_common <- brier_score(
  test_common$y_exceed,
  test_common$p_enet
)

# Persistence: common subset
brier_persist <- brier_score(
  test_common$y_exceed,
  test_common$p_persist
)

# Brier score difference
delta_brier <- brier_enet_common - brier_persist

# Display results
brier_comparison <- tibble(
  model = c(
    "Elastic Net (full test set)",
    "Elastic Net (common subset)",
    "Persistence (common subset)"
  ),
  n = c(
    nrow(test_predictions),
    nrow(test_common),
    nrow(test_common)
  ),
  Brier = c(
    brier_enet,
    brier_enet_common,
    brier_persist
  )
)

brier_comparison
delta_brier
logloss_enet


# ---- 6B. Calibration Intercept and Slope ----

# Convert predicted probabilities to log odds
test_predictions <- test_predictions |>
  mutate(
    lp_enet = qlogis(p_enet)
  )

# Calibration intercept (slope fixed at 1)
cal_intercept_fit <- glm(
  y_exceed ~ 1 + offset(lp_enet),
  family = binomial(link = "logit"),
  data = test_predictions
)

cal_intercept <- unname(coef(cal_intercept_fit)[1])

# Calibration slope (slope freely estimated)
cal_slope_fit <- glm(
  y_exceed ~ lp_enet,
  family = binomial(link = "logit"),
  data = test_predictions
)

cal_slope <- unname(coef(cal_slope_fit)[2])

# Summarize calibration metrics
calibration_summary <- tibble(
  metric = c(
    "Observed prevalence",
    "Mean predicted probability",
    "Calibration intercept",
    "Calibration slope"
  ),
  estimate = c(
    mean(test_predictions$y_exceed),
    mean(test_predictions$p_enet),
    cal_intercept,
    cal_slope
  ),
  ideal = c(
    NA_real_,
    mean(test_predictions$y_exceed),
    0,
    1
  )
)

calibration_summary


# ---- 6C. Calibration Plot ----

calibration_bins <- test_predictions |>
  mutate(
    risk_decile = ntile(p_enet, 10)
  ) |>
  group_by(risk_decile) |>
  summarise(
    n = n(),
    mean_predicted = mean(p_enet),
    observed_rate = mean(y_exceed),
    min_predicted = min(p_enet),
    max_predicted = max(p_enet),
    .groups = "drop"
  )

calibration_bins


calibration_plot <- ggplot(
  calibration_bins,
  aes(x = mean_predicted, y = observed_rate)
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "gray60"
  ) +
  geom_line(
    color = "#0072B2",
    linewidth = 1
  ) +
  geom_point(
    color = "#0072B2",
    size = 3
  ) +
  scale_x_continuous(
    breaks = seq(0, 1, 0.2),
    limits = c(0, 1)
  ) +
  scale_y_continuous(
    breaks = seq(0, 1, 0.2),
    limits = c(0, 1)
  ) +
  labs(
    title = "Calibration on the Held-Out Test Set",
    subtitle = sprintf(
      "n = 4,251 | Intercept = %.3f | Slope = %.3f",
      cal_intercept,
      cal_slope
    ),
    x = "Mean Predicted Probability",
    y = "Observed Exceedance Proportion"
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold")
  )

calibration_plot


ggsave(
  filename = "output/final_test_calibration.png",
  plot = calibration_plot,
  width = 7,
  height = 6,
  dpi = 300
)


# ---- 6D. Temporal Block Bootstrap ----

set.seed(707)

B <- 2000
block_length <- 14

# Assign observations to calendar-based temporal blocks
test_boot <- test_predictions |>
  mutate(
    block_id = as.integer(
      target_date - min(target_date)
    ) %/% block_length + 1L
  )

# Inspect temporal blocks
block_summary <- test_boot |>
  group_by(block_id) |>
  summarise(
    start_date = min(target_date),
    end_date = max(target_date),
    n_days = n_distinct(target_date),
    n_stations = n_distinct(station),
    n_obs = n(),
    n_events = sum(y_exceed),
    n_persist = sum(!is.na(p_persist)),
    .groups = "drop"
  )

print(block_summary, n = Inf)

# Verify block structure
n_distinct(test_boot$block_id)
summary(block_summary$n_obs)
sum(block_summary$n_obs)


# Function to calculate bootstrap performance metrics
calculate_boot_metrics <- function(dat) {
  
  # Full-sample outcomes and predictions
  y <- dat$y_exceed
  p <- dat$p_enet
  lp <- qlogis(p)
  
  # Primary AUROC
  auc_full <- as.numeric(
    pROC::auc(
      pROC::roc(
        y, p,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )
  )
  
  # Overall probabilistic performance
  brier_full <- brier_score(y, p)
  logloss_full <- log_loss(y, p)
  
  # Calibration intercept
  intercept_fit <- glm(
    y ~ 1 + offset(lp),
    family = binomial()
  )
  
  intercept <- unname(coef(intercept_fit)[1])
  
  # Calibration slope
  slope_fit <- glm(
    y ~ lp,
    family = binomial()
  )
  
  slope <- unname(coef(slope_fit)[2])
  
  # Common subset for paired comparisons
  common <- dat |>
    filter(!is.na(p_persist))
  
  auc_enet_common <- as.numeric(
    pROC::auc(
      pROC::roc(
        common$y_exceed,
        common$p_enet,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )
  )
  
  auc_persist <- as.numeric(
    pROC::auc(
      pROC::roc(
        common$y_exceed,
        common$p_persist,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )
  )
  
  delta_auc <- auc_enet_common - auc_persist
  
  delta_brier <- 
    brier_score(common$y_exceed, common$p_enet) -
    brier_score(common$y_exceed, common$p_persist)
  
  # Return all metrics
  c(
    AUROC = auc_full,
    Brier = brier_full,
    LogLoss = logloss_full,
    CalIntercept = intercept,
    CalSlope = slope,
    DeltaAUROC = delta_auc,
    DeltaBrier = delta_brier
  )
}


# Verify metric function on original test set
point_estimates <- calculate_boot_metrics(test_boot)

round(point_estimates, 6)


# Split data into temporal blocks
boot_blocks <- split(
  test_boot,
  test_boot$block_id
)

n_blocks <- length(boot_blocks)

# Function to generate one bootstrap sample
resample_blocks <- function() {
  
  sampled_blocks <- sample.int(
    n = n_blocks,
    size = n_blocks,
    replace = TRUE
  )
  
  bind_rows(boot_blocks[sampled_blocks])
}

# Test one bootstrap replicate
set.seed(707)

boot_example <- resample_blocks()

nrow(boot_example)
mean(boot_example$y_exceed)

round(calculate_boot_metrics(boot_example), 6)


# Run temporal block bootstrap
set.seed(707)

boot_results <- replicate(
  B,
  calculate_boot_metrics(resample_blocks())
)

# Transpose so each row represents one replicate
boot_results <- as_tibble(t(boot_results))

# Verify bootstrap results
dim(boot_results)
head(boot_results)
colSums(is.na(boot_results))

stopifnot(
  nrow(boot_results) == B,
  ncol(boot_results) == length(point_estimates),
  all(is.finite(as.matrix(boot_results)))
)


# Calculate percentile bootstrap confidence intervals
bootstrap_ci <- tibble(
  metric = names(point_estimates),
  estimate = as.numeric(point_estimates),
  boot_mean = sapply(boot_results, mean),
  boot_se = sapply(boot_results, sd),
  lower_95 = sapply(
    boot_results,
    quantile,
    probs = 0.025
  ),
  upper_95 = sapply(
    boot_results,
    quantile,
    probs = 0.975
  )
)

print(bootstrap_ci, n = Inf, width = Inf)


# Save bootstrap distributions
saveRDS(
  boot_results,
  "output/final_test_bootstrap_results.rds"
)

# Save confidence interval summary
write_csv(
  bootstrap_ci,
  "output/final_test_bootstrap_ci.csv"
)


# ---- 6E. Overall Test Performance Summary ----

final_performance <- bootstrap_ci |>
  mutate(
    metric = recode(
      metric,
      AUROC = "AUROC",
      Brier = "Brier score",
      LogLoss = "Log loss",
      CalIntercept = "Calibration intercept",
      CalSlope = "Calibration slope",
      DeltaAUROC = "AUROC difference vs. persistence",
      DeltaBrier = "Brier difference vs. persistence"
    ),
    n = c(
      rep(nrow(test_predictions), 5),
      rep(nrow(test_common), 2)
    ),
    CI_95 = sprintf(
      "(%.3f, %.3f)",
      lower_95,
      upper_95
    )
  ) |>
  select(
    metric,
    n,
    estimate,
    boot_se,
    lower_95,
    upper_95,
    CI_95
  )

print(final_performance, n = Inf, width = Inf)

# Save numerical results
write_csv(
  final_performance,
  "output/final_test_performance.csv"
)

# Create report-ready table
final_performance_display <- final_performance |>
  transmute(
    Metric = metric,
    N = n,
    Estimate = sprintf("%.3f", estimate),
    `95% CI` = CI_95
  )

knitr::kable(
  final_performance_display,
  caption = paste(
    "Held-out test performance with 95% percentile",
    "confidence intervals from 2,000 temporal",
    "block bootstrap replicates."
  )
)


# ---- 7A. Load Cross-Validation Predictions ----

oof_predictions <- read_csv(
  "output/oof_predictions.csv",
  show_col_types = FALSE
)

# Inspect available validation strategies
unique(oof_predictions$scheme)

# Inspect dataset
dim(oof_predictions)
head(oof_predictions)
colSums(is.na(oof_predictions))

# Summarize validation strategies
oof_summary <- oof_predictions |>
  group_by(scheme) |>
  summarise(
    n = n(),
    n_folds = n_distinct(cv_fold),
    n_stations = n_distinct(station),
    start_date = min(target_date),
    end_date = max(target_date),
    n_events = sum(y_exceed),
    prevalence = mean(y_exceed),
    .groups = "drop"
  )

print(oof_summary, width = Inf)


# Retain the three primary validation strategies
oof_eval <- oof_predictions |>
  filter(
    scheme %in% c(
      "random_5fold",
      "blocked_gap_6fold",
      "spatiotemporal_loso_12fold"
    )
  )

# Integrity checks
stopifnot(
  !anyNA(oof_eval$p_enet_min),
  !anyNA(oof_eval$y_exceed),
  all(oof_eval$p_enet_min >= 0 &
        oof_eval$p_enet_min <= 1),
  all(oof_eval$y_exceed %in% c(0, 1)),
  all(oof_eval$target_date < as.Date("2016-03-01")),
  anyDuplicated(
    oof_eval[, c("scheme", "station", "date")]
  ) == 0L
)

nrow(oof_eval)


# ---- 7B. Pooled Cross-Validation Performance ----

calculate_performance <- function(y, p) {
  
  # Discrimination
  auc <- as.numeric(
    pROC::auc(
      pROC::roc(
        y, p,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )
  )
  
  # Overall probabilistic performance
  brier <- brier_score(y, p)
  logloss <- log_loss(y, p)
  
  # Logit-transformed predicted probabilities
  lp <- qlogis(p)
  
  # Calibration intercept
  intercept_fit <- glm(
    y ~ 1 + offset(lp),
    family = binomial()
  )
  
  # Calibration slope
  slope_fit <- glm(
    y ~ lp,
    family = binomial()
  )
  
  tibble(
    n = length(y),
    prevalence = mean(y),
    mean_predicted = mean(p),
    AUROC = auc,
    Brier = brier,
    LogLoss = logloss,
    CalIntercept = unname(coef(intercept_fit)[1]),
    CalSlope = unname(coef(slope_fit)[2])
  )
}


# Verify predicted probability ranges
oof_eval |>
  group_by(scheme) |>
  summarise(
    min_p = min(p_enet_min),
    max_p = max(p_enet_min),
    n_boundary = sum(
      p_enet_min == 0 | p_enet_min == 1
    ),
    .groups = "drop"
  )

stopifnot(
  all(oof_eval$p_enet_min > 0),
  all(oof_eval$p_enet_min < 1)
)

# Calculate pooled OOF performance
cv_performance <- oof_eval |>
  group_by(scheme) |>
  group_modify(
    ~ calculate_performance(
      y = .x$y_exceed,
      p = .x$p_enet_min
    )
  ) |>
  ungroup()

print(cv_performance, width = Inf)


# Calculate held-out test performance
test_performance <- calculate_performance(
  y = test_predictions$y_exceed,
  p = test_predictions$p_enet
) |>
  mutate(
    scheme = "held_out_test",
    .before = 1
  )

# Combine CV and test results
validation_performance <- bind_rows(
  cv_performance,
  test_performance
) |>
  mutate(
    scheme = factor(
      scheme,
      levels = c(
        "random_5fold",
        "blocked_gap_6fold",
        "spatiotemporal_loso_12fold",
        "held_out_test"
      )
    )
  ) |>
  arrange(scheme)

print(validation_performance, width = Inf)


# ---- 7C. Cross-Validation Optimism ----

cv_optimism <- cv_performance |>
  mutate(
    AUROC_optimism = AUROC - test_performance$AUROC,
    
    Brier_optimism = test_performance$Brier - Brier,
    
    LogLoss_optimism = test_performance$LogLoss - LogLoss,
    
    CalIntercept_abs_diff = abs(
      CalIntercept - test_performance$CalIntercept
    ),
    
    CalSlope_abs_diff = abs(
      CalSlope - test_performance$CalSlope
    )
  ) |>
  select(
    scheme,
    AUROC_optimism,
    Brier_optimism,
    LogLoss_optimism,
    CalIntercept_abs_diff,
    CalSlope_abs_diff
  )

print(cv_optimism, width = Inf)


# Extract AUROC optimism by strategy
random_optimism <- cv_optimism |>
  filter(scheme == "random_5fold") |>
  pull(AUROC_optimism)

blocked_optimism <- cv_optimism |>
  filter(scheme == "blocked_gap_6fold") |>
  pull(AUROC_optimism)

# Absolute reduction in optimism
optimism_reduction <- 
  random_optimism - blocked_optimism

# Relative reduction in optimism
optimism_reduction_pct <- 
  100 * optimism_reduction / random_optimism

random_optimism
blocked_optimism
optimism_reduction
optimism_reduction_pct


# Compare absolute deviations from held-out performance
cv_absolute_error <- cv_optimism |>
  transmute(
    scheme,
    AUROC = abs(AUROC_optimism),
    Brier = abs(Brier_optimism),
    LogLoss = abs(LogLoss_optimism),
    CalIntercept = CalIntercept_abs_diff,
    CalSlope = CalSlope_abs_diff
  )

print(cv_absolute_error, width = Inf)

# Identify closest CV strategy for each metric
closest_cv <- cv_absolute_error |>
  pivot_longer(
    cols = -scheme,
    names_to = "metric",
    values_to = "absolute_difference"
  ) |>
  group_by(metric) |>
  slice_min(
    order_by = absolute_difference,
    n = 1,
    with_ties = TRUE
  ) |>
  ungroup()

print(closest_cv, n = Inf, width = Inf)


# ---- 7C. Visualization ----

scheme_labels <- c(
  random_5fold = "Random CV",
  blocked_gap_6fold = "Blocked CV",
  spatiotemporal_loso_12fold = "LOSO CV",
  held_out_test = "Held-out test"
)

metric_labels <- c(
  AUROC = "AUROC",
  Brier = "Brier score",
  LogLoss = "Log loss",
  CalIntercept = "Calibration intercept",
  CalSlope = "Calibration slope"
)

validation_plot_data <- validation_performance |>
  pivot_longer(
    cols = c(
      AUROC, Brier, LogLoss,
      CalIntercept, CalSlope
    ),
    names_to = "metric",
    values_to = "value"
  ) |>
  mutate(
    scheme = factor(
      scheme,
      levels = names(scheme_labels),
      labels = unname(scheme_labels)
    ),
    metric = factor(
      metric,
      levels = names(metric_labels),
      labels = unname(metric_labels)
    )
  )

# Held-out test reference values
test_reference <- validation_plot_data |>
  filter(scheme == "Held-out test")

# Performance comparison plot
validation_plot <- ggplot(
  validation_plot_data,
  aes(x = scheme, y = value, color = scheme)
) +
  geom_hline(
    data = test_reference,
    aes(yintercept = value),
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_point(size = 3.5) +
  facet_wrap(
    ~ metric,
    scales = "free_y",
    ncol = 3
  ) +
  scale_color_manual(
    values = c(
      "Random CV" = "#D55E00",
      "Blocked CV" = "#0072B2",
      "LOSO CV" = "#009E73",
      "Held-out test" = "#333333"
    )
  ) +
  labs(
    title = "Performance Across Validation Strategies",
    subtitle = "Dashed lines indicate held-out test performance",
    x = NULL,
    y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(
      angle = 30,
      hjust = 1
    ),
    strip.text = element_text(face = "bold")
  )

print(validation_plot)

ggsave(
  "output/validation_performance_comparison.png",
  validation_plot,
  width = 11,
  height = 7,
  dpi = 300
)


# Prepare optimism plot data
optimism_plot_data <- cv_optimism |>
  select(
    scheme,
    AUROC_optimism,
    Brier_optimism,
    LogLoss_optimism
  ) |>
  pivot_longer(
    cols = -scheme,
    names_to = "metric",
    values_to = "optimism"
  ) |>
  mutate(
    scheme = factor(
      scheme,
      levels = names(scheme_labels)[1:3],
      labels = unname(scheme_labels[1:3])
    ),
    metric = factor(
      metric,
      levels = c(
        "AUROC_optimism",
        "Brier_optimism",
        "LogLoss_optimism"
      ),
      labels = c(
        "AUROC",
        "Brier score",
        "Log loss"
      )
    )
  )

# Optimism comparison plot
optimism_plot <- ggplot(
  optimism_plot_data,
  aes(
    x = scheme,
    y = optimism,
    fill = scheme
  )
) +
  geom_hline(
    yintercept = 0,
    color = "gray40"
  ) +
  geom_col(width = 0.65) +
  facet_wrap(
    ~ metric,
    scales = "free_y",
    nrow = 1
  ) +
  scale_fill_manual(
    values = c(
      "Random CV" = "#D55E00",
      "Blocked CV" = "#0072B2",
      "LOSO CV" = "#009E73"
    )
  ) +
  labs(
    title = "Observed Cross-Validation Optimism",
    subtitle = "Positive values indicate optimism relative to held-out performance",
    x = NULL,
    y = "Observed optimism"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(
      angle = 30,
      hjust = 1
    ),
    strip.text = element_text(face = "bold")
  )

print(optimism_plot)

ggsave(
  "output/cv_optimism_comparison.png",
  optimism_plot,
  width = 10,
  height = 5,
  dpi = 300
)


write_csv(
  validation_performance,
  "output/validation_performance_comparison.csv"
)

write_csv(
  cv_optimism,
  "output/cv_optimism.csv"
)

write_csv(
  cv_absolute_error,
  "output/cv_absolute_error.csv"
)

write_csv(
  closest_cv,
  "output/closest_cv_strategy.csv"
)


# ---- 8A. Subgroup Distributions ----

# Distribution by monitoring station
station_summary <- test_predictions |>
  group_by(station) |>
  summarise(
    n = n(),
    n_events = sum(y_exceed),
    n_nonevents = sum(y_exceed == 0),
    prevalence = mean(y_exceed),
    mean_predicted = mean(p_enet),
    .groups = "drop"
  ) |>
  arrange(station)

print(station_summary, n = Inf, width = Inf)

# Distribution by season
season_summary <- test_predictions |>
  group_by(season) |>
  summarise(
    n = n(),
    n_events = sum(y_exceed),
    n_nonevents = sum(y_exceed == 0),
    prevalence = mean(y_exceed),
    mean_predicted = mean(p_enet),
    .groups = "drop"
  )

print(season_summary, n = Inf, width = Inf)

# Verify subgroup totals
sum(station_summary$n)
sum(season_summary$n)

sum(station_summary$n_events)
sum(season_summary$n_events)

# Verify both outcome classes are present
stopifnot(
  all(station_summary$n_events > 0),
  all(station_summary$n_nonevents > 0),
  all(season_summary$n_events > 0),
  all(season_summary$n_nonevents > 0)
)


# ---- 8B. Performance by Monitoring Station ----

station_performance <- test_predictions |>
  group_by(station) |>
  group_modify(
    ~ calculate_performance(
      y = .x$y_exceed,
      p = .x$p_enet
    )
  ) |>
  ungroup() |>
  mutate(
    prediction_bias = mean_predicted - prevalence
  )

print(station_performance, n = Inf, width = Inf)


# Summarize station-level performance variability
station_performance_range <- station_performance |>
  summarise(
    across(
      c(
        AUROC,
        Brier,
        LogLoss,
        CalIntercept,
        CalSlope,
        prediction_bias
      ),
      list(
        min = min,
        max = max,
        mean = mean,
        sd = sd
      )
    )
  ) |>
  pivot_longer(
    cols = everything(),
    names_to = c("metric", ".value"),
    names_sep = "_(?=[^_]+$)"
  ) |>
  mutate(
    range = max - min
  )

print(station_performance_range, width = Inf)


# Rank stations by AUROC
station_performance |>
  select(
    station,
    n,
    prevalence,
    AUROC,
    Brier,
    CalIntercept,
    CalSlope,
    prediction_bias
  ) |>
  arrange(desc(AUROC)) |>
  print(n = Inf, width = Inf)


# ---- 8C. Performance by Season ----

season_performance <- test_predictions |>
  group_by(season) |>
  group_modify(
    ~ calculate_performance(
      y = .x$y_exceed,
      p = .x$p_enet
    )
  ) |>
  ungroup() |>
  mutate(
    prediction_bias = mean_predicted - prevalence
  )

print(season_performance, n = Inf, width = Inf)


# Summarize seasonal performance variability
season_performance_range <- season_performance |>
  summarise(
    across(
      c(
        AUROC,
        Brier,
        LogLoss,
        CalIntercept,
        CalSlope,
        prediction_bias
      ),
      list(
        min = min,
        max = max,
        mean = mean,
        sd = sd
      )
    )
  ) |>
  pivot_longer(
    cols = everything(),
    names_to = c("metric", ".value"),
    names_sep = "_(?=[^_]+$)"
  ) |>
  mutate(
    range = max - min
  )

print(season_performance_range, width = Inf)


# Compare geographic and seasonal heterogeneity
subgroup_heterogeneity <- station_performance_range |>
  select(
    metric,
    station_range = range,
    station_sd = sd
  ) |>
  left_join(
    season_performance_range |>
      select(
        metric,
        season_range = range,
        season_sd = sd
      ),
    by = "metric"
  )

print(subgroup_heterogeneity, width = Inf)


# Compare seasonal prevalence across training and test
seasonal_drift <- station_day |>
  group_by(season, period) |>
  summarise(
    n = n(),
    n_events = sum(y_exceed),
    prevalence = mean(y_exceed),
    .groups = "drop"
  ) |>
  pivot_wider(
    names_from = period,
    values_from = c(n, n_events, prevalence)
  ) |>
  mutate(
    prevalence_change =
      prevalence_test - prevalence_train,
    
    prevalence_change_pp =
      100 * prevalence_change
  )

print(seasonal_drift, n = Inf, width = Inf)


# ---- 8D. Subgroup Visualization ----

subgroup_metric_labels <- c(
  AUROC = "AUROC",
  Brier = "Brier score",
  CalIntercept = "Calibration intercept",
  CalSlope = "Calibration slope"
)

# Prepare station performance data
station_plot_data <- station_performance |>
  mutate(
    station = reorder(station, AUROC)
  ) |>
  pivot_longer(
    cols = c(AUROC, Brier, CalIntercept, CalSlope),
    names_to = "metric",
    values_to = "value"
  ) |>
  mutate(
    metric = factor(
      metric,
      levels = names(subgroup_metric_labels),
      labels = unname(subgroup_metric_labels)
    )
  )

# Overall held-out performance reference
subgroup_reference <- test_performance |>
  pivot_longer(
    cols = c(AUROC, Brier, CalIntercept, CalSlope),
    names_to = "metric",
    values_to = "value"
  ) |>
  mutate(
    metric = factor(
      metric,
      levels = names(subgroup_metric_labels),
      labels = unname(subgroup_metric_labels)
    )
  )

# Station performance plot
station_plot <- ggplot(
  station_plot_data,
  aes(x = value, y = station)
) +
  geom_vline(
    data = subgroup_reference,
    aes(xintercept = value),
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_point(
    size = 3,
    color = "#0072B2"
  ) +
  facet_wrap(
    ~ metric,
    scales = "free_x",
    ncol = 2
  ) +
  labs(
    title = "Model Performance by Monitoring Station",
    subtitle = "Dashed lines indicate overall held-out performance",
    x = NULL,
    y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    axis.text.y = element_text(size = 9),
    strip.text = element_text(face = "bold"),
    panel.spacing.y = grid::unit(1.2, "cm")
  )

print(station_plot)

ggsave(
  "output/station_performance.png",
  station_plot,
  width = 11,
  height = 12,
  dpi = 300
)


# Prepare seasonal performance data
season_plot_data <- season_performance |>
  pivot_longer(
    cols = c(AUROC, Brier, CalIntercept, CalSlope),
    names_to = "metric",
    values_to = "value"
  ) |>
  mutate(
    metric = factor(
      metric,
      levels = names(subgroup_metric_labels),
      labels = unname(subgroup_metric_labels)
    )
  )

# Seasonal performance plot
season_plot <- ggplot(
  season_plot_data,
  aes(x = season, y = value, color = season)
) +
  geom_hline(
    data = subgroup_reference,
    aes(yintercept = value),
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_point(size = 3.5) +
  facet_wrap(
    ~ metric,
    scales = "free_y",
    ncol = 2
  ) +
  scale_color_manual(
    values = c(
      spring = "#009E73",
      summer = "#E69F00",
      autumn = "#D55E00",
      winter = "#0072B2"
    )
  ) +
  scale_x_discrete(
    labels = c(
      spring = "Spring",
      summer = "Summer",
      autumn = "Autumn",
      winter = "Winter"
    )
  ) +
  labs(
    title = "Model Performance by Season",
    subtitle = "Dashed lines indicate overall held-out performance",
    x = NULL,
    y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none",
    strip.text = element_text(face = "bold")
  )

print(season_plot)

ggsave(
  "output/season_performance.png",
  season_plot,
  width = 9,
  height = 6,
  dpi = 300
)


# Prepare seasonal prevalence and prediction data
drift_plot_data <- seasonal_drift |>
  select(
    season,
    prevalence_train,
    prevalence_test
  ) |>
  left_join(
    season_performance |>
      select(season, mean_predicted),
    by = "season"
  ) |>
  pivot_longer(
    cols = -season,
    names_to = "measure",
    values_to = "probability"
  ) |>
  mutate(
    measure = factor(
      measure,
      levels = c(
        "prevalence_train",
        "prevalence_test",
        "mean_predicted"
      ),
      labels = c(
        "Training prevalence",
        "Test prevalence",
        "Test predicted risk"
      )
    )
  )

# Seasonal prevalence drift plot
drift_plot <- ggplot(
  drift_plot_data,
  aes(
    x = season,
    y = probability,
    fill = measure
  )
) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7
  ) +
  scale_fill_manual(
    values = c(
      "Training prevalence" = "#999999",
      "Test prevalence" = "#333333",
      "Test predicted risk" = "#0072B2"
    )
  ) +
  scale_y_continuous(
    labels = scales::label_percent(accuracy = 1)
  ) +
  scale_x_discrete(
    labels = c(
      spring = "Spring",
      summer = "Summer",
      autumn = "Autumn",
      winter = "Winter"
    )
  ) +
  labs(
    title = "Seasonal Prevalence Drift and Predicted Risk",
    x = NULL,
    y = "Exceedance probability",
    fill = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom"
  )

print(drift_plot)

ggsave(
  "output/seasonal_prevalence_drift.png",
  drift_plot,
  width = 10,
  height = 5,
  dpi = 300
)


# Save subgroup evaluation results
write_csv(
  station_performance,
  "output/station_performance.csv"
)

write_csv(
  season_performance,
  "output/season_performance.csv"
)

write_csv(
  station_performance_range,
  "output/station_performance_range.csv"
)

write_csv(
  season_performance_range,
  "output/season_performance_range.csv"
)

write_csv(
  subgroup_heterogeneity,
  "output/subgroup_heterogeneity.csv"
)

write_csv(
  seasonal_drift,
  "output/seasonal_prevalence_drift.csv"
)


station_plot <- station_plot +
  theme(
    axis.text.y = element_text(size = 10)
  )


# ---- 9A. Confident Misclassifications ----

lower_threshold <- 0.10
upper_threshold <- 0.90

# Step 1: Identify confident predictions and errors
error_data <- test_predictions |>
  mutate(
    error_category = case_when(
      p_enet >= upper_threshold & y_exceed == 0 ~
        "Confident false positive",
      
      p_enet <= lower_threshold & y_exceed == 1 ~
        "Confident false negative",
      
      p_enet >= upper_threshold & y_exceed == 1 ~
        "Confident true positive",
      
      p_enet <= lower_threshold & y_exceed == 0 ~
        "Confident true negative",
      
      TRUE ~ "Intermediate probability"
    )
  )

# Summarize prediction categories
error_summary <- error_data |>
  count(error_category) |>
  mutate(
    proportion = n / sum(n),
    percentage = 100 * proportion
  )

print(error_summary, n = Inf, width = Inf)

# Extract confident misclassifications
confident_errors <- error_data |>
  filter(
    error_category %in% c(
      "Confident false positive",
      "Confident false negative"
    )
  )

# Total number of confident errors
nrow(confident_errors)

# Proportion of all predictions that are confident errors
mean(
  error_data$error_category %in% c(
    "Confident false positive",
    "Confident false negative"
  )
)


# Step 2: Evaluate error rates among confident predictions

confidence_summary <- error_data |>
  mutate(
    confidence_group = case_when(
      p_enet <= lower_threshold ~ "Low predicted risk",
      p_enet >= upper_threshold ~ "High predicted risk",
      TRUE ~ "Intermediate probability"
    )
  ) |>
  group_by(confidence_group) |>
  summarise(
    n = n(),
    n_events = sum(y_exceed),
    observed_rate = mean(y_exceed),
    mean_predicted = mean(p_enet),
    n_confident_errors = sum(
      error_category %in% c(
        "Confident false positive",
        "Confident false negative"
      )
    ),
    .groups = "drop"
  ) |>
  mutate(
    confident_error_rate = if_else(
      confidence_group == "Intermediate probability",
      NA_real_,
      n_confident_errors / n
    )
  )

print(confidence_summary, n = Inf, width = Inf)


# Step 3: Inspect the most confident errors

# Ten most confident false positives
confident_errors |>
  filter(
    error_category == "Confident false positive"
  ) |>
  arrange(desc(p_enet)) |>
  select(
    station,
    target_date,
    season,
    p_enet,
    y_exceed,
    y_pm25_next,
    PM25_today_mean,
    exceed_today
  ) |>
  slice_head(n = 10) |>
  print(width = Inf)

# Ten most confident false negatives
confident_errors |>
  filter(
    error_category == "Confident false negative"
  ) |>
  arrange(p_enet) |>
  select(
    station,
    target_date,
    season,
    p_enet,
    y_exceed,
    y_pm25_next,
    PM25_today_mean,
    exceed_today
  ) |>
  slice_head(n = 10) |>
  print(width = Inf)


# ---- 9B. Geographic and Seasonal Error Distributions ----

# Function to summarize confident errors within subgroups
summarize_confident_errors <- function(dat) {
  
  dat |>
    summarise(
      n = n(),
      
      n_low_confident = sum(
        p_enet <= lower_threshold
      ),
      
      n_high_confident = sum(
        p_enet >= upper_threshold
      ),
      
      n_confident = n_low_confident + n_high_confident,
      
      n_confident_fp = sum(
        error_category == "Confident false positive"
      ),
      
      n_confident_fn = sum(
        error_category == "Confident false negative"
      ),
      
      n_confident_errors = n_confident_fp + n_confident_fn,
      
      .groups = "drop"
    ) |>
    mutate(
      confident_coverage = n_confident / n,
      
      overall_confident_error_rate =
        n_confident_errors / n,
      
      conditional_confident_error_rate = if_else(
        n_confident > 0,
        n_confident_errors / n_confident,
        NA_real_
      ),
      
      high_risk_error_rate = if_else(
        n_high_confident > 0,
        n_confident_fp / n_high_confident,
        NA_real_
      ),
      
      low_risk_error_rate = if_else(
        n_low_confident > 0,
        n_confident_fn / n_low_confident,
        NA_real_
      )
    )
}


# Step 1: Geographic distribution of confident errors

station_errors <- error_data |>
  group_by(station) |>
  summarize_confident_errors() |>
  arrange(desc(conditional_confident_error_rate))

print(station_errors, n = Inf, width = Inf)


# Step 2: Seasonal distribution of confident errors

season_errors <- error_data |>
  group_by(season) |>
  summarize_confident_errors()

print(season_errors, n = Inf, width = Inf)


# Step 3: Temporal clustering of confident errors

date_errors <- error_data |>
  group_by(target_date) |>
  summarize_confident_errors() |>
  filter(n_confident_errors > 0) |>
  arrange(desc(n_confident_errors), target_date)

print(date_errors, n = Inf, width = Inf)


# Number of unique dates with confident errors
nrow(date_errors)

# Number of dates with errors at multiple stations
sum(date_errors$n_confident_errors > 1)

# Proportion of confident errors occurring on dates
# with errors at multiple stations
date_errors |>
  summarise(
    n_errors = sum(n_confident_errors),
    
    n_clustered_errors = sum(
      n_confident_errors[n_confident_errors > 1]
    ),
    
    proportion_clustered =
      n_clustered_errors / n_errors
  ) |>
  print(width = Inf)


# Step 4: Inspect dates with the most confident errors

date_errors |>
  select(
    target_date,
    n,
    n_confident,
    n_confident_fp,
    n_confident_fn,
    n_confident_errors,
    conditional_confident_error_rate
  ) |>
  slice_head(n = 10) |>
  print(width = Inf)


# Step 5: Verify subgroup totals

stopifnot(
  sum(station_errors$n) == nrow(error_data),
  sum(season_errors$n) == nrow(error_data),
  
  sum(station_errors$n_confident_errors) ==
    nrow(confident_errors),
  
  sum(season_errors$n_confident_errors) ==
    nrow(confident_errors),
  
  sum(date_errors$n_confident_errors) ==
    nrow(confident_errors)
)


# ---- 9C. Pollution Transitions and Predictor Characteristics ----

pm25_threshold <- 75

# Step 1: Characterize daily pollution transitions

error_characteristics <- error_data |>
  mutate(
    pm25_change = y_pm25_next - PM25_today_mean,
    
    abs_pm25_change = abs(pm25_change),
    
    distance_from_threshold =
      abs(y_pm25_next - pm25_threshold),
    
    pollution_transition = case_when(
      is.na(exceed_today) ~ NA_character_,
      
      exceed_today == TRUE & y_exceed == 1 ~
        "Persistent exceedance",
      
      exceed_today == FALSE & y_exceed == 0 ~
        "Persistent non-exceedance",
      
      exceed_today == TRUE & y_exceed == 0 ~
        "Exceedance to non-exceedance",
      
      exceed_today == FALSE & y_exceed == 1 ~
        "Non-exceedance to exceedance"
    ),
    
    confident_prediction =
      p_enet <= lower_threshold |
      p_enet >= upper_threshold,
    
    confident_error = error_category %in% c(
      "Confident false positive",
      "Confident false negative"
    )
  )


# Step 2: Compare pollution characteristics
# across confident prediction categories

pollution_characteristics_summary <- error_characteristics |>
  filter(confident_prediction) |>
  group_by(error_category) |>
  summarise(
    n = n(),
    
    n_missing_today = sum(is.na(PM25_today_mean)),
    
    mean_pm25_today =
      mean(PM25_today_mean, na.rm = TRUE),
    
    median_pm25_today =
      median(PM25_today_mean, na.rm = TRUE),
    
    mean_pm25_next = mean(y_pm25_next),
    
    median_pm25_next = median(y_pm25_next),
    
    mean_change =
      mean(pm25_change, na.rm = TRUE),
    
    median_change =
      median(pm25_change, na.rm = TRUE),
    
    median_abs_change =
      median(abs_pm25_change, na.rm = TRUE),
    
    median_distance_threshold =
      median(distance_from_threshold),
    
    .groups = "drop"
  )

print(
  pollution_characteristics_summary,
  n = Inf,
  width = Inf
)


# Step 3: Evaluate confident errors by pollution transition

transition_errors <- error_characteristics |>
  filter(!is.na(pollution_transition)) |>
  group_by(pollution_transition) |>
  summarise(
    n = n(),
    
    n_confident = sum(confident_prediction),
    
    n_confident_fp = sum(
      error_category == "Confident false positive"
    ),
    
    n_confident_fn = sum(
      error_category == "Confident false negative"
    ),
    
    n_confident_errors = sum(confident_error),
    
    .groups = "drop"
  ) |>
  mutate(
    confident_coverage = n_confident / n,
    
    overall_confident_error_rate =
      n_confident_errors / n,
    
    conditional_confident_error_rate = if_else(
      n_confident > 0,
      n_confident_errors / n_confident,
      NA_real_
    )
  )

print(transition_errors, n = Inf, width = Inf)


# Distribution of pollution transitions
# among confident errors

error_transition_summary <- error_characteristics |>
  filter(confident_error) |>
  mutate(
    pollution_transition = replace_na(
      pollution_transition,
      "Missing previous-day status"
    )
  ) |>
  count(error_category, pollution_transition) |>
  group_by(error_category) |>
  mutate(
    proportion = n / sum(n)
  ) |>
  ungroup()

print(error_transition_summary, n = Inf, width = Inf)


# Step 4: Evaluate proximity to the exceedance threshold

threshold_proximity <- error_characteristics |>
  filter(confident_prediction) |>
  group_by(error_category) |>
  summarise(
    n = n(),
    
    min_pm25_next = min(y_pm25_next),
    
    median_pm25_next = median(y_pm25_next),
    
    max_pm25_next = max(y_pm25_next),
    
    median_distance_threshold =
      median(distance_from_threshold),
    
    n_within_5 = sum(
      distance_from_threshold <= 5
    ),
    
    n_within_10 = sum(
      distance_from_threshold <= 10
    ),
    
    n_within_15 = sum(
      distance_from_threshold <= 15
    ),
    
    proportion_within_5 = n_within_5 / n,
    
    proportion_within_10 = n_within_10 / n,
    
    proportion_within_15 = n_within_15 / n,
    
    .groups = "drop"
  )

print(threshold_proximity, n = Inf, width = Inf)


# Verify totals

stopifnot(
  sum(pollution_characteristics_summary$n) ==
    sum(error_characteristics$confident_prediction),
  
  sum(error_transition_summary$n) ==
    nrow(confident_errors),
  
  sum(threshold_proximity$n) ==
    sum(error_characteristics$confident_prediction)
)


# ---- 9D. Error Visualization ----

# Step 1: Seasonal confident error rates

season_error_plot <- ggplot(
  season_errors,
  aes(
    x = season,
    y = conditional_confident_error_rate,
    fill = season
  )
) +
  geom_col(width = 0.65) +
  geom_text(
    aes(
      label = sprintf(
        "%.1f%%\n(%d/%d)",
        100 * conditional_confident_error_rate,
        n_confident_errors,
        n_confident
      )
    ),
    vjust = -0.3,
    size = 3.5
  ) +
  scale_fill_manual(
    values = c(
      spring = "#009E73",
      summer = "#E69F00",
      autumn = "#D55E00",
      winter = "#0072B2"
    )
  ) +
  scale_x_discrete(
    labels = c(
      spring = "Spring",
      summer = "Summer",
      autumn = "Autumn",
      winter = "Winter"
    )
  ) +
  scale_y_continuous(
    labels = scales::label_percent(),
    expand = expansion(mult = c(0, 0.25))
  ) +
  labs(
    title = "Confident Error Rates by Season",
    subtitle = "Conditional on predicted risk <= 10% or >= 90%",
    x = NULL,
    y = "Conditional confident error rate"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none"
  )

print(season_error_plot)

ggsave(
  "output/seasonal_confident_errors.png",
  season_error_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# Step 2: Temporal clustering of confident errors

date_error_plot_data <- date_errors |>
  select(
    target_date,
    n_confident_fp,
    n_confident_fn
  ) |>
  pivot_longer(
    cols = -target_date,
    names_to = "error_type",
    values_to = "n_errors"
  ) |>
  mutate(
    error_type = recode(
      error_type,
      n_confident_fp = "False positive",
      n_confident_fn = "False negative"
    )
  ) |>
  filter(n_errors > 0)

date_error_plot <- ggplot(
  date_error_plot_data,
  aes(
    x = target_date,
    y = n_errors,
    fill = error_type
  )
) +
  geom_col(width = 0.9) +
  scale_fill_manual(
    values = c(
      "False positive" = "#D55E00",
      "False negative" = "#0072B2"
    )
  ) +
  scale_x_date(
    date_breaks = "1 month",
    date_labels = "%b\n%Y",
    limits = c(
      min(test_predictions$target_date) - 3,
      max(test_predictions$target_date) + 3
    )
  ) +
  scale_y_continuous(
    breaks = seq(0, 8, 2)
  ) +
  labs(
    title = "Temporal Clustering of Confident Errors",
    subtitle = "Confident misclassifications across monitoring stations",
    x = "Target date",
    y = "Number of confident errors",
    fill = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom"
  )

print(date_error_plot)

ggsave(
  "output/temporal_confident_errors.png",
  date_error_plot,
  width = 12,
  height = 5,
  dpi = 300
)


# Step 3: Confident errors by pollution transition

transition_plot_data <- transition_errors |>
  mutate(
    pollution_transition = factor(
      pollution_transition,
      levels = c(
        "Persistent non-exceedance",
        "Persistent exceedance",
        "Exceedance to non-exceedance",
        "Non-exceedance to exceedance"
      )
    ),
    transition_type = if_else(
      pollution_transition %in% c(
        "Persistent non-exceedance",
        "Persistent exceedance"
      ),
      "Persistent status",
      "Changing status"
    )
  )

transition_error_plot <- ggplot(
  transition_plot_data,
  aes(
    x = conditional_confident_error_rate,
    y = pollution_transition,
    fill = transition_type
  )
) +
  geom_col(width = 0.65) +
  geom_text(
    aes(
      label = sprintf(
        "%.1f%% (%d/%d)",
        100 * conditional_confident_error_rate,
        n_confident_errors,
        n_confident
      )
    ),
    hjust = -0.1,
    size = 3.5
  ) +
  scale_fill_manual(
    values = c(
      "Persistent status" = "#0072B2",
      "Changing status" = "#D55E00"
    )
  ) +
  scale_x_continuous(
    labels = scales::label_percent(),
    expand = expansion(mult = c(0, 0.35))
  ) +
  labs(
    title = "Confident Error Rates by Pollution Transition",
    subtitle = "Conditional on confident predictions with known previous-day status",
    x = "Conditional confident error rate",
    y = NULL,
    fill = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom"
  )

print(transition_error_plot)

ggsave(
  "output/pollution_transition_errors.png",
  transition_error_plot,
  width = 11,
  height = 5,
  dpi = 300
)


# Step 4: Previous-day versus target-day PM2.5

pollution_scatter_data <- error_characteristics |>
  filter(
    confident_prediction,
    !is.na(PM25_today_mean)
  ) |>
  mutate(
    error_category = factor(
      error_category,
      levels = c(
        "Confident true negative",
        "Confident true positive",
        "Confident false negative",
        "Confident false positive"
      )
    )
  )

pollution_scatter_plot <- ggplot(
  pollution_scatter_data,
  aes(
    x = PM25_today_mean,
    y = y_pm25_next,
    color = error_category
  )
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dotted",
    color = "gray50"
  ) +
  geom_vline(
    xintercept = pm25_threshold,
    linetype = "dashed",
    color = "gray40"
  ) +
  geom_hline(
    yintercept = pm25_threshold,
    linetype = "dashed",
    color = "gray40"
  ) +
  geom_point(
    alpha = 0.65,
    size = 2
  ) +
  facet_wrap(
    ~ error_category,
    ncol = 2,
    labeller = labeller(
      error_category = c(
        "Confident true negative" = "True negative",
        "Confident true positive" = "True positive",
        "Confident false negative" = "False negative",
        "Confident false positive" = "False positive"
      )
    )
  ) +
  scale_color_manual(
    values = c(
      "Confident true negative" = "#0072B2",
      "Confident true positive" = "#009E73",
      "Confident false negative" = "#D55E00",
      "Confident false positive" = "#D55E00"
    )
  ) +
  coord_equal() +
  labs(
    title = "Pollution Transitions Among Confident Predictions",
    subtitle = "Dashed: exceedance threshold; dotted: no daily change",    x = expression(
      "Previous-day mean PM"[2.5] ~ (mu*g/m^3)
    ),
    y = expression(
      "Target-day mean PM"[2.5] ~ (mu*g/m^3)
    )
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none",
    strip.text = element_text(face = "bold")
  )

print(pollution_scatter_plot)

ggsave(
  "output/confident_prediction_pollution_transitions.png",
  pollution_scatter_plot,
  width = 10,
  height = 10,
  dpi = 300
)


# Step 5: Save error analysis results

write_csv(
  error_summary,
  "output/confident_error_summary.csv"
)

write_csv(
  confidence_summary,
  "output/confidence_summary.csv"
)

write_csv(
  confident_errors,
  "output/confident_misclassifications.csv"
)

write_csv(
  station_errors,
  "output/station_confident_errors.csv"
)

write_csv(
  season_errors,
  "output/season_confident_errors.csv"
)

write_csv(
  date_errors,
  "output/date_confident_errors.csv"
)

write_csv(
  pollution_characteristics_summary,
  "output/error_pollution_characteristics.csv"
)

write_csv(
  transition_errors,
  "output/pollution_transition_errors.csv"
)

write_csv(
  error_transition_summary,
  "output/error_transition_summary.csv"
)

write_csv(
  threshold_proximity,
  "output/error_threshold_proximity.csv"
)


# ---- Verification: Output File Inventory ----

output_files <- list.files(
  "output",
  recursive = TRUE,
  full.names = TRUE
)

output_inventory <- tibble(
  file = output_files,
  size_kb = round(
    file.info(output_files)$size / 1024,
    2
  )
)

print(output_inventory, n = Inf, width = Inf)

# Count files by type
output_inventory |>
  mutate(
    extension = tools::file_ext(file)
  ) |>
  count(extension) |>
  print(n = Inf)


# ---- Verification A: Held-Out Performance ----

options(digits = 10)

# Read saved performance results
verify_test_performance <- read_csv(
  "output/final_test_performance.csv",
  show_col_types = FALSE
)

print(
  verify_test_performance,
  n = Inf,
  width = Inf
)


# Read saved bootstrap confidence intervals
verify_bootstrap_ci <- read_csv(
  "output/final_test_bootstrap_ci.csv",
  show_col_types = FALSE
)

print(
  verify_bootstrap_ci,
  n = Inf,
  width = Inf
)


# Verify saved test predictions
verify_test_predictions <- read_csv(
  "output/final_test_predictions.csv",
  show_col_types = FALSE
)

verify_test_predictions |>
  summarise(
    n = n(),
    n_stations = n_distinct(station),
    first_target_date = min(target_date),
    last_target_date = max(target_date),
    n_events = sum(y_exceed),
    n_nonevents = sum(y_exceed == 0),
    prevalence = mean(y_exceed),
    mean_predicted = mean(p_enet),
    n_persistence_available = sum(!is.na(p_persist)),
    n_persistence_missing = sum(is.na(p_persist)),
    n_missing_enet = sum(is.na(p_enet))
  ) |>
  print(width = Inf)


# Verify number of bootstrap replicates
verify_bootstrap_results <- readRDS(
  "output/final_test_bootstrap_results.rds"
)

str(verify_bootstrap_results, max.level = 1)


options(pillar.sigfig = 8)

print(
  verify_bootstrap_ci,
  n = Inf,
  width = Inf
)

# Verify relative improvement over persistence
verify_test_predictions |>
  filter(!is.na(p_persist)) |>
  summarise(
    n = n(),
    brier_enet = mean((y_exceed - p_enet)^2),
    brier_persistence = mean((y_exceed - p_persist)^2),
    absolute_reduction = brier_persistence - brier_enet,
    relative_reduction_pct =
      100 * absolute_reduction / brier_persistence
  ) |>
  print(width = Inf)


# ---- Verification B: Cross-Validation Comparison ----

# Pooled cross-validation and held-out performance
verify_validation_performance <- read_csv(
  "output/validation_performance_comparison.csv",
  show_col_types = FALSE
)

print(
  verify_validation_performance,
  n = Inf,
  width = Inf
)


# Observed cross-validation optimism
verify_cv_optimism <- read_csv(
  "output/cv_optimism.csv",
  show_col_types = FALSE
)

print(
  verify_cv_optimism,
  n = Inf,
  width = Inf
)


# Absolute differences from held-out performance
verify_cv_absolute_error <- read_csv(
  "output/cv_absolute_error.csv",
  show_col_types = FALSE
)

print(
  verify_cv_absolute_error,
  n = Inf,
  width = Inf
)


# Closest validation strategy for each metric
verify_closest_cv <- read_csv(
  "output/closest_cv_strategy.csv",
  show_col_types = FALSE
)

print(
  verify_closest_cv,
  n = Inf,
  width = Inf
)


# ---- Verification C: Geographic and Seasonal Subgroups ----

options(pillar.sigfig = 8)

# Station-specific performance
verify_station_performance <- read_csv(
  "output/station_performance.csv",
  show_col_types = FALSE
)

print(
  verify_station_performance,
  n = Inf,
  width = Inf
)


# Season-specific performance
verify_season_performance <- read_csv(
  "output/season_performance.csv",
  show_col_types = FALSE
)

print(
  verify_season_performance,
  n = Inf,
  width = Inf
)


# Station-specific performance variability
verify_station_range <- read_csv(
  "output/station_performance_range.csv",
  show_col_types = FALSE
)

print(
  verify_station_range,
  n = Inf,
  width = Inf
)


# Season-specific performance variability
verify_season_range <- read_csv(
  "output/season_performance_range.csv",
  show_col_types = FALSE
)

print(
  verify_season_range,
  n = Inf,
  width = Inf
)


# Comparison of geographic and seasonal heterogeneity
verify_subgroup_heterogeneity <- read_csv(
  "output/subgroup_heterogeneity.csv",
  show_col_types = FALSE
)

print(
  verify_subgroup_heterogeneity,
  n = Inf,
  width = Inf
)


# Seasonal prevalence drift
verify_seasonal_drift <- read_csv(
  "output/seasonal_prevalence_drift.csv",
  show_col_types = FALSE
)

print(
  verify_seasonal_drift,
  n = Inf,
  width = Inf
)


# ---- Verification D: Confident Misclassification Analysis ----

options(pillar.sigfig = 8)

error_files <- c(
  "confident_error_summary.csv",
  "confidence_summary.csv",
  "station_confident_errors.csv",
  "season_confident_errors.csv",
  "date_confident_errors.csv",
  "error_pollution_characteristics.csv",
  "pollution_transition_errors.csv",
  "error_transition_summary.csv",
  "error_threshold_proximity.csv"
)

# Read and print saved summary tables
for (f in error_files) {
  
  cat("\n\n========================================\n")
  cat(f, "\n")
  cat("========================================\n")
  
  dat <- read_csv(
    file.path("output", f),
    show_col_types = FALSE
  )
  
  print(dat, n = Inf, width = Inf)
}

# Verify individual confident misclassifications
verify_confident_errors <- read_csv(
  "output/confident_misclassifications.csv",
  show_col_types = FALSE
)

cat("\n\nIndividual confident misclassification records:\n")

verify_confident_errors |>
  summarise(
    n_errors = n(),
    n_dates = n_distinct(target_date),
    n_stations = n_distinct(station),
    n_false_positives = sum(
      error_category == "Confident false positive"
    ),
    n_false_negatives = sum(
      error_category == "Confident false negative"
    ),
    n_missing_previous_day = sum(is.na(exceed_today))
  ) |>
  print(width = Inf)