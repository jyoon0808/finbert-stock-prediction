# FinBERT correction to the frozen price LSTM

The conditional-mean target is the next close-to-close stock return minus the corresponding SPY return. The experiment uses the original two-seed price LSTM as its fixed starting forecast. The new Ridge regressions learn prediction errors observed after the LSTM's 2021 training cutoff. Every candidate and the selection rule appear in [MEAN_PROTOCOL.md](../MEAN_PROTOCOL.md).

A sentiment correction won the comparison among the three FinBERT families on 374 validation dates. Its inputs include recent positive-minus-negative FinBERT probabilities and their interactions with the latest price move. The fitted return correction uses the common price and news-count variables as well. All selected coefficients were fitted once using labels available through December 29, 2023. All test predictions therefore use the same fitted correction. This temporal evaluation uses retrospective data whose market outcomes have also been studied for other purposes.

| Date-balanced RMSE, basis points | Frozen price LSTM | Price-and-count correction | Selected sentiment correction |
|---|---:|---:|---:|
| Pooled validation, July 2022–December 2023 | 163.25595 | 163.24980 | 163.24350 |
| 2024–2025 test decisions | 184.85651 | 184.83772 | 184.83227 |
| January–November 2026 test decisions | 233.31198 | 233.29759 | 233.28508 |
| All 730 test decisions | 201.24738 | 201.23030 | 201.22233 |

Across 21,170 held-out stock-days, the selected correction reduced the frozen LSTM's RMSE by **0.02505 basis points**. Its pooled mean squared error gain was 10.08 bp² with a paired 95% interval of −6.42 to 27.32 bp². Against the separately tuned coverage control it gained 3.21 bp², with an interval of −3.22 to 9.90 bp². The prespecified statistical improvement criterion was unmet. The fitted full-embedding and PCA corrections also produced very small changes on this panel.

The direction metric counts a positive forecast as predicted outperformance of SPY. Accuracy was 50.15% for the selected correction and 50.17% for the frozen price LSTM. The mean correction was selected for squared error.

The CLI commands are `python mean_model.py validate` and `python mean_model.py evaluate` from the study directory. Validation writes the choice and input hashes to [selection.json](selection.json). Evaluation checks the lock before computing held-out scores. [Predictions](predictions.csv.gz) carry the signal date, next-session label date, ticker, target, article count and every forecast. [Validation grid](validation.csv) · [Test scores](holdout_metrics.csv) · [Paired intervals](paired_effects.csv)
