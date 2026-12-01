# Direct LSTM test of next-session outperformance

This protocol was written before computing validation or test scores for this classification experiment. Earlier work examined other models and forecasting or trading objectives over overlapping years. The 2024–2026 evaluation is a retrospective comparison with model choices restricted to pre-2024 directional results.

## Target, timeline and inputs

Predict whether the stock's next-session adjusted close-to-close return exceeds the corresponding SPY return. The signal is produced after the decision-day close, once all price inputs are observable. Label 1 means a strictly positive difference. Ties are label 0. Use the project's fixed 29 stocks and the same eligible stock-days for every arm. A valid decision requires 20 consecutive trading sessions of complete price features and an observed next-session target. The final outcome date is November 30, 2026. Periods are defined by the decision date. Each January fit uses only earlier decisions whose label date is strictly before the first decision of that year.

The input sequence has 20 steps and three nested conditions. The price condition receives stock daily return, same-day SPY-relative return, daily change in log volume and 10-session return volatility. Coverage adds a news-present indicator and log(1 + article count). FinBERT adds the positive, negative and neutral daily probabilities and eight principal components of daily pooled 768-dimensional headline CLS vectors. PCA uses up to 8,000 chronologically spaced observed training stock-days and a fixed random seed of 17. Scalers use dates covered by permitted training sequences. Coverage count and text scalers use observed news rows only. Center and scale, clip continuous inputs to ±6, and set all missing news channels to zero. Allocation of network input dimensions is constant across arms; withheld inputs are exact zeros.

## Development choices

Fit on expanding data beginning in 2015. Use calendar decision years 2021, 2022 and 2023 as consecutive validation folds. Within each condition compare two neural architectures and checkpoints after two and six epochs. Early fusion uses one 12-unit LSTM on concatenated daily inputs. Late fusion uses an eight-unit LSTM for prices and a four-unit LSTM for news, then one linear logistic output on their final hidden states. Every input condition has the same parameter count within a given architecture. No pretrained return model or portfolio result is used.

Use Adam (learning rate 0.001), unweighted binary cross-entropy on logits, batches of 512, gradient norm clipping at 1, and independent runs with seeds 17 and 43. Average seed probabilities before scoring. Use threshold candidates 0.48, 0.50 and 0.52, predicting 1 at or above the chosen cutoff. Choose the setting per arm with the highest pooled validation accuracy. Break ties by higher balanced accuracy, lower Brier score, early fusion, two epochs, closest threshold to 0.50, then lower threshold. All three arms have the same selection budget. Report each configuration and the frozen settings.

## Evaluation and attribution

Refit annually in 2024, 2025 and 2026 under the same past-label rule and retain the locked configurations. The primary outcome is all-stock directional accuracy. Also report balanced accuracy, directional AUC, Brier score, assigned-positive fraction, actual-positive fraction, annual accuracy and accuracy on stock-days with same-day news. Include a predictor using the training-period majority and both constant directions as descriptive baselines.

For FinBERT minus price, FinBERT minus coverage, and coverage minus price, compare correct/incorrect decisions on identical stock-days. Resample entire daily cross sections together in circular moving blocks of 21 sessions. Use 5,000 draws with seed 2026 and percentile 95% intervals for the paired accuracy difference. Report all predictions, labels, probabilities and decisions. Distinguish whole-pipeline gain over prices from additional semantic-content gain over the coverage control. A positive all-stock point estimate alone is insufficient to claim a reliable gain. This is a forecasting test and has no transaction-cost or portfolio-return interpretation.

As a matched-setting check, also apply the FinBERT-selected architecture, epoch count and decision threshold to separately fitted price-only and coverage-only networks. Compare those paired accuracies with FinBERT on the same test decisions. This fixes the input-independent parts of the model choice. It was specified before training.
