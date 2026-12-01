# Secondary gated-fusion test

After inspecting the original 29-stock results and before scoring the 12 new issuers, we added one separate validation-selected forecast family. It confines the influence of FinBERT to signals where recent headlines are available. The original external transfer of the locked sentiment correction remains the primary replication. Both evaluations use the entire external panel including dates without news.

Only the original 29 stocks with matured outcomes before 2024 may enter gated-model training and selection. Freeze the chosen rule and weights before loading external forecasts or outcomes for scoring. Compare the gated model with the corresponding coverage/base prediction and the frozen price LSTM. Show both point estimates, paired intervals, and the number of affected stock-days. For robustness report Holm-adjusted one-sided tests across the two externally transferred methods for each corresponding comparator. Keep all comparisons, including any reversals.

If the external encoder can export the frozen checkpoint's daily headline coordinates in the same pass, also replay the original 2021 price-only and dense-embedding LSTMs on the 12 new issuers. This is a descriptive, unchanged-checkpoint transfer with no external hyperparameter or threshold selection. Report it alongside the signed-return models regardless of direction.

### Addendum recorded before external forecasts were scored

The encoder can export the daily CLS vectors. This permits one additional matched calibration of the original price, coverage and dense recurrent models. That calibration will be chosen and fixed using the original companies and only pre-2024 outcomes. The direct-sequence comparison is supplementary. Expand the adjustment across externally fitted method choices from two to three for each corresponding comparator; retain the original and gated analyses unchanged. All three methods will be reported. The unchanged old-checkpoint replay remains descriptive.
