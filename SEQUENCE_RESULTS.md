# Recalibrating the original sequence forecasts

Three original two-seed LSTMs supplied the recurrent features for this comparison. The price model used market data alone. The coverage model also received headline presence and counts. The dense model additionally received eight coordinates of each day's pooled FinBERT headline vector. A linear correction fitted to each model's 24 final hidden-state coordinates was added to the same original price forecast. The three corrections independently selected a ridge penalty of 10 on 2022–2023 validation data. Their final fit used 14,500 original-cohort stock-days with outcomes through December 29, 2023. [Protocol](SEQUENCE_TRANSFER.md) · [Validation grid](sequence_results/validation_pooled.csv) · [Frozen settings](sequence_results/lock.json)

| Forecast RMSE in basis points | Original 29 stocks, 2024–November 2026 | External 12 stocks, 2024–2025 |
| --- | ---: | ---: |
| Original price LSTM | 201.2474 | 167.1865 |
| Original coverage LSTM | 201.2816 | 167.3043 |
| Original dense LSTM | 201.3712 | 167.3517 |
| Recalibrated price | 201.1845 | 167.0597 |
| Recalibrated coverage | 201.1851 | 167.0544 |
| Recalibrated dense | 201.2038 | 167.0384 |
| Recalibrated dense with all text coordinates set to zero | 201.2016 | 167.0358 |

On the 6,012 external stock-days, the recalibrated dense model reduced RMSE by 0.1481 basis points relative to the original price LSTM (95% paired interval 0.0115 to 0.2814). The corresponding improvement over the recalibrated price model was 0.0213 basis points (−0.0136 to 0.0557). Against recalibrated coverage it was 0.0160 basis points (−0.0073 to 0.0394). Zeroing the dense model's eight text inputs at every sequence step slightly lowered its external RMSE, by 0.0026 basis points. The comparison with the original price model therefore does not establish how much of the apparent gain came from reading the headlines. [External paired intervals](sequence_results/external/comparisons.csv)

On the 21,170 original-cohort stock-days, adding dense sequence features raised RMSE by 0.0193 basis points relative to the recalibrated price model and 0.0187 relative to recalibrated coverage. Both intervals included zero. This supplementary design was chosen after earlier original-cohort results were known. The external coefficients were fixed before any returns from the 12 new issuers entered scoring. The two cohorts overlap in time. [Original-cohort paired intervals](sequence_results/primary/comparisons.csv)

## Reproduction

Run these commands in a second copy of the study directory to regenerate the coefficients and forecasts. The external stage uses the included numeric grids in `external/data.npz` and `external/dense.npz`. Each scoring stage verifies the frozen code, readouts and checkpoint hashes.

```shell
python sequence_transfer.py fit
python sequence_transfer.py primary
python sequence_transfer.py external
```

The [development check](sequence_results/development_check.json) compares all 43,500 raw checkpoint outputs with the team's archived 2022–2023 forecasts. The largest absolute difference was 0.000361 basis points. The [original-cohort ledger](sequence_results/primary/predictions.csv.gz) and [external ledger](sequence_results/external/predictions.csv.gz) contain every forecast, outcome and matched intervention.
