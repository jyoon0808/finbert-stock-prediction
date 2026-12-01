# FinBERT and next-session outperformance

The price-only LSTM classified 50.808% of stock-days correctly. Adding headline counts and FinBERT representations yielded 50.803%, one fewer correct prediction across 21,170 stock-days. The target was whether a stock would outperform SPY from the signal-day close to the next close. All three models forecast the same 29 stocks on 730 dates, from January 2, 2024 through November 27, 2026. The last outcome was observed November 30, 2026.

| Forecast inputs | Accuracy | Balanced accuracy | ROC AUC | Predicted outperformance |
| --- | ---: | ---: | ---: | ---: |
| Prices | 50.808% | 49.940% | 0.4954 | 0.65% |
| Prices and headline counts | 50.827% | 49.958% | 0.4954 | 0.56% |
| Prices, counts and FinBERT | 50.803% | 49.937% | 0.4961 | 0.71% |
| Always predict no outperformance | 50.879% | 50.000% | 0.5000 | 0.00% |

The three models rarely predicted outperformance, although 49.121% of stocks outperformed on the next session. Pre-2024 validation independently selected the same late-fusion architecture, two training epochs and a 0.52 probability cutoff for all three input sets. The FinBERT model corrected 30 price-only errors and introduced 31. Its accuracy difference from price alone was −0.005 percentage points (95% paired interval −0.080 to +0.061). Its difference from the headline-count model was −0.024 points (−0.109 to +0.052). Both intervals used 5,000 resamples of 21-session blocks, preserving each day's stock cross section.

On the 8,539 stock-days with same-session news inputs, accuracies were 50.826% for prices, 50.814% with counts and 50.802% with FinBERT. The additional headline information did not improve directional accuracy in this comparison. The underlying news archive changed in 2024, and the evaluation was retrospective. These results describe the specified universe and forecast horizon.

## Inspect or reproduce the comparison

The [protocol](DIRECTION_PROTOCOL.md) records the features, training cutoffs and decision rules. The [validation grid](direction_results/validation_grid.csv) contains all candidates. The [frozen selection](direction_results/frozen_selection.json) identifies the winners. The [individual forecasts](direction_results/holdout_predictions.csv.gz), [accuracy by year and news coverage](direction_results/holdout_metrics.csv), [paired comparisons](direction_results/paired_accuracy.csv) and [annual fitting dates](direction_results/holdout_splits.csv) provide the underlying results.

Run both commands from the study directory with the dependencies listed in `requirements.txt`. They write a fresh run separately from the supplied results.

```shell
python direction_model.py select --results replay_direction
python direction_model.py evaluate --results replay_direction
```
