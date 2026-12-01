# Predicting Next-Day Excess Returns: Price-Only LSTM vs. LSTM with FinBERT

The study asks whether adding financial headline information to a price LSTM improves the prediction of a stock's next-session return relative to SPY. It evaluates return errors and the accuracy of outperformance classifications on matching stock-days.

- [Results summary](summary.md) gives the absolute errors, differences, confidence intervals and comparison with simpler controls.
- [Reproduction instructions](REPRODUCE.md) explain how to recompute the scores and refit the models using the included numerical data.
- [Study protocol](PROTOCOL.md) describes the three original comparisons, chronological model selection and uncertainty tests.
- [Issuer-transfer protocol](external/PROTOCOL.md) describes the separate application to twelve additional companies.
