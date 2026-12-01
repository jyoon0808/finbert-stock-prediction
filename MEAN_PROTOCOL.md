# Registered conditional-mean experiment

## Question and comparison

Does a supervised correction using FinBERT headline information reduce squared error for the next trading session's stock return minus SPY's return? The baseline replays both original price-only LSTM checkpoints and averages their predictions on the common price panel. The weights stay fixed. All proposals below predict that same return in decimal units after the signal close.

## Chronology and endpoints

* Start fitting return corrections in January 2022, after the last label seen by the frozen price LSTM. Use every available ticker on each eligible decision date. The three expanding validation books are July–December 2022, January–June 2023 and July–December 2023. Require the target exit date to precede the next book's start at every boundary. The first six months of 2022 supply initial training.
* Pool the validation dates with equal weight. For each family choose the penalty with the lowest date-balanced mean squared error. An exact tie prefers stronger regularization. Choose the best of the three semantic families on this same validation measure. Report validation results for every candidate. No outcome from 2024 or later enters selection.
* Refit once on matured post-2021 labels available before 2024, with the selected configuration for each family. Freeze coefficients, scaling and auxiliary transforms over 2024–November 2026. Score decision dates with an observed next-session label; December 2025 to January 2026 crosses the boundary between descriptive subperiods and remains in the pooled chronological test. Assign split summaries by decision date.
* Primary outcome is the mean of within-date mean squared errors, and RMSE is its square root. Compare the locked semantic candidate with both the raw frozen LSTM and the separately tuned coverage control. Report a zero-return forecast and a price-only supervised correction alongside them. Report other semantic families at their preselected settings as secondary results.
* Use 5,000 paired circular resamples of 21 consecutive decision dates, seed 20261202, for two-sided 95% percentile intervals on the baseline-minus-semantic difference in daily MSE. A claim of demonstrated improvement requires the locked semantic forecast to beat both baselines on pooled validation and future pooled test MSE, and the lower bound against each to exceed zero on the pooled test. Also show separate test windows, date-balanced MAE and directional accuracy.

## Fixed candidate set

Every correction predicts the realized return minus the frozen LSTM forecast. Use a linear Ridge regression, date-balanced training weights, an explicitly penalized constant, and the same penalties 0.1, 1, 10 and 100 times the total training weight for each family. Z-score inputs using training rows only and clip to ±5 training standard deviations. Scale semantic blocks wider than 16 columns by sqrt(16 / block width) after standardization. Do not change features, losses or penalties after opening test errors.

1. Price correction. Inputs are the frozen LSTM prediction, the four original daily price/volume variables, recent five-session relative-return mean and the current relative-return shock scaled by 10-session stock volatility.
2. Coverage correction. Add current news presence and log count, five-session fraction of sessions with news, 21-session log aggregate count, and the current news indicator times the relative-return shock. This allows different current-market-reaction coefficients with and without coverage.
3. Sentiment. Add current signed valence (positive minus negative probability), article-count-weighted five- and 21-session valence, current valence deviation from the preceding 63-session issuer mean on observed days, signed valence times the current relative-return shock, and absolute valence times that shock.
4. Dense PCA. Fit 16 PCA axes to at most 8,000 chronologically spaced stock-day CLS vectors observed through 2021 (randomized SVD, seed 1701, four power iterations). Add today's coordinates, count-weighted five-session coordinates, deviation from the previous 63-session issuer mean on observed days, and today's coordinates times the return shock. These four blocks contain 64 features.
5. Full dense. Add all 768 current CLS coordinates centered on the same pre-2022 PCA training sample mean. This tests whether reducing the embedding loses usable predictive variation.

Missing headline features are zero before scaling. Trailing means use article-count weights. A current innovation is zero when the current or historical source observations needed to form it are absent. Clip the magnitude of the initial relative-return shock to 4. All price, count and language inputs are dated by the already aligned signal close. The study uses retrospective archives whose publisher coverage changes from 2024. It evaluates forecasting on recorded data.
