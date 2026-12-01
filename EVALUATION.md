# Independent forecast evaluation

`evaluate_study.py` reads the three saved holdout forecast files and their development-selection records. It checks the date, issuer and realized return against the common price panel. All three families must cover the same 21,170 stock-days. It also checks the direction labels and agreement with the locked classification thresholds. The scorer has no model-fitting or selection step.

## Scores and uncertainty

Each signal session receives equal weight. The return score averages squared errors across the eligible firms within each date and across dates, then takes the square root. RMSE is displayed in basis points of next-session abnormal return. The direction score is the fraction of correct binary predictions within a date, averaged across dates. A zero abnormal return belongs to the nonpositive class. Accuracy gains are displayed in percentage points.

The paired circular block bootstrap resamples 21 consecutive sessions at a time, carries the full cross section and all forecasts together, and truncates the final block to the original number of dates. The script uses 5,000 draws with seed 20261202. It recomputes each RMSE and its paired difference within each resample. The two-sided 95% percentile intervals are individual intervals. Bootstrapping already fitted forecasts estimates uncertainty across the recorded sessions, conditional on the models, stocks and retrieval process. It does not cover all sources of training, index or universe uncertainty.

The one-sided tests use the date-level difference in mean squared error or accuracy, oriented so that a positive value favors FinBERT. For each test, subtract the observed mean difference from each bootstrap mean to obtain a centered null distribution. The p-value is one plus the number of null draws at least as large as the observed mean, divided by 5,001. The three tests against price receive one Holm correction and the three tests against coverage receive a separate Holm correction. The pooled all-stock population supplies those six registered tests. Per-period results, news-only results, matched-setting direction comparisons and original checkpoint transfer are descriptive. The pooled comparison accounts for unequal period lengths. [Diebold and Mariano on forecast loss differences](https://doi.org/10.1080/07350015.1995.10524599) · [Holm on sequentially rejective multiple tests](https://doi.org/10.2307/4615733)

## Files

| Output under `evaluation/` | Contents |
| --- | --- |
| `performance.csv` | Absolute score and pointwise 95% interval for each arm and reporting population |
| `comparisons.csv` | Paired FinBERT improvement, pointwise 95% interval, sample size and registered test results |
| `date_level_scores.csv.gz` | Daily cross-sectional mean loss or accuracy, with the number of eligible stocks |
| `outcomes.json` | Primary findings, input and lock hashes, holdout dates and bootstrap settings |

Run `python evaluate_study.py --self-test` to check known numerical answers for ticker grouping, return and direction gains, equal forecasts, circular resampling and Holm adjustment. Run `python evaluate_study.py` to replay the full assessment. Each family's original stock-level predictions remain in its own result directory.
