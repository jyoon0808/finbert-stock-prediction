# Supplementary gated-tone results

The frozen 5-session rule opens when the count-weighted absolute signed tone reaches 0.30. Development selected a penalty of 1 for the signed-tone coefficients. The choice used 374 validation dates across the original 29 companies, and the gate opened on 151 of 10,846 validation stock-days. The final fit used 500 dates with outcomes through December 29, 2023.

| Development file | Contents |
| --- | --- |
| `validation.csv` | Fold boundaries, active counts and mean squared errors in squared decimal-return units for all candidate windows and penalties |
| `validation_pooled.csv` | Candidate ranking by pooled date-balanced validation MSE |
| `selection.json` | Chosen window, penalties, fitted control and tone coefficients, scales, training dates and reproducibility hashes |

For the selected candidate, full-panel validation RMSE was 163.2399 return basis points, compared with 163.2458 for the same gate without signed tone, 163.2498 for ordinary coverage and 163.2559 for the raw price LSTM. These validation comparisons took part in choosing the candidate.

`gated_model.py develop` fits the development models. `gated_model.py transfer` applies the locked coefficients and writes stock-level external forecasts, score summaries, paired intervals and a source audit. In `external_predictions.csv.gz`, the `active` indicator identifies forecasts where signed tone can affect the result. On inactive observations the three calibrated forecasts are exactly equal. The primary contrast for this supplement compares `signed_tone` with `matched_gate`. Both have the same text-derived confidence indicator. Their difference isolates the fitted signed-tone terms.

## External results

The gate activated on 1,565 of 6,012 external stock-days (26.03%) across 490 sessions and all 12 issuers. It activated on 1.39% of development validation stock-days. The two samples involve different firms and headline archives, which limits an interpretation of that difference.

| Full-panel external forecast | RMSE in return basis points |
| --- | ---: |
| Raw price LSTM | 167.1865 |
| Ordinary coverage | 167.1845 |
| Same gate without signed tone | 167.3276 |
| Same gate with signed tone | 167.5120 |

Adding signed tone increased full-panel RMSE by 0.1843 basis points versus the matched gate. The paired 95% interval for the improvement was −0.4113 to +0.0457 basis points, with a one-sided superiority p-value of 0.9456. On the prespecified active-only diagnostic, signed tone increased date-balanced RMSE by 0.9830 basis points. All 4,447 inactive forecasts agreed exactly. The full-panel transfer provides no evidence of a forecasting gain from this supplementary rule.
