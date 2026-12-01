# Diagnostic for the selected return correction

This follow-up was specified after the main return comparison showed a small out-of-sample RMSE reduction for a FinBERT sentiment correction. It diagnoses that particular fitted model; it does not select a new architecture or create another confirmatory sample.

Recover the fitted weights from the recorded 2022–2023 training data and selected penalty. Check all held-out forecasts against the archived predictions. Compare three assignments with this same model on every held-out stock-day.

1. Actual features use the recorded headline sentiment.
2. Neutral features set the six standardized sentiment inputs to their training means, holding the return LSTM and every nonsemantic contribution fixed.
3. For 999 random assignments, shuffle FinBERT polarity among companies on the same day with the exact same positive article count. Keep pre-2024 inputs and fitted coefficients fixed. Recalculate the 5- and 21-day article-weighted averages, 63-day issuer-relative innovations and interactions with the recipient's own price move. Preserve missing-news cells and the complete market and article-count histories. Use seed 20261202 and all held-out days.

Report the actual and neutral RMSE, shuffle median, central 95% range and number of shuffled RMSEs at least as low as the actual one. A price error difference here measures sensitivity to these specific model inputs in this archive. Cross-issuer exchangeability is an assumption of the simulation. No trading-return endpoint or accuracy subgroup is selected.
