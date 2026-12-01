# Predicting Next-Day Excess Returns: Price-Only LSTM vs. LSTM with FinBERT

**Does FinBERT help an LSTM predict how much a stock will outperform or underperform SPY by the next close?** We tested two ways to use the news. Feeding headline embeddings directly into the LSTM increased forecast error in both groups of stocks. Using FinBERT sentiment to adjust the price LSTM’s forecast reduced error slightly in both groups. The 95% confidence intervals for those reductions include zero.

| Test sample | Price-only LSTM | LSTM with headline embeddings | Price LSTM with sentiment correction |
|---|---:|---:|---:|
| Original 29 stocks, 2024–Nov 2026 | 201.247 | 201.371 | **201.222** |
| Additional 12 stocks, 2024–2025 | 167.187 | 167.352 | **167.181** |

Values are root mean squared errors (RMSE) in basis points. Lower values mean more accurate return forecasts. A basis point is 0.01 percentage points. Each row compares forecasts for the same stocks on the same dates. [Sequence model scores](SEQUENCE_RESULTS.md) · [Sentiment correction scores](mean_results/README.md) · [External sentiment scores](external/results/metrics.json)

## What improved?

At each close, the LSTM used 20 trading days of price and volume data to forecast how much a stock would outperform or underperform SPY by the next close. We kept its fitted weights fixed. A second model learned a small correction to its forecast using the tone of headlines, recent article counts and how the stock had already moved. Before 2024, we compared this sentiment approach with compressed and full FinBERT headline embeddings. Sentiment gave the lowest validation error among those three text representations. We fitted the selected correction through December 2023 and kept it fixed throughout testing.

| Forecast dates | Original price LSTM | LSTM with price and count correction | LSTM with price, count and FinBERT sentiment correction |
|---|---:|---:|---:|
| 2024–2025 decisions | 184.857 | 184.838 | **184.832** |
| Jan–Nov 2026 decisions | 233.312 | 233.298 | **233.285** |
| All 730 trading dates | 201.247 | 201.230 | **201.222** |

The pooled reduction relative to the original LSTM was about **0.012% of its RMSE**. Its paired 95% confidence interval was **−0.016 to +0.068 basis points**, with positive values favoring FinBERT. Against the count control, the interval was **−0.008 to +0.025 basis points**. The one-sided Holm-adjusted p-values were 0.382 and 0.497, respectively. These figures support a small observed reduction in this historical sample. Sampling uncertainty is large relative to the gain. [Scores for every model and period](evaluation/performance.csv) · [Paired differences and intervals](evaluation/comparisons.csv)

## Did the same correction transfer to other companies?

We fixed 12 additional issuers and the 2024–2025 test dates before examining their forecast results. We then applied the same LSTM, correction coefficients and feature scales used for the original cohort. On all **6,012 stock-days**, the price LSTM scored **167.187 bp**, the count control **167.184 bp** and the FinBERT sentiment correction **167.181 bp**. The gain versus the original price LSTM was **0.0059 bp** (95% interval **−0.0505 to +0.0625 bp**). Against the matched count correction it was **0.0039 bp** (−0.0286 to +0.0361 bp). The direction of the return-error difference repeated in new companies. These companies share calendar dates with the original cohort, and the effect remains too small to distinguish reliably from sampling variation. [New-issuer estimates](external/results/metrics.json) · [Transfer protocol](external/PROTOCOL.md)

## Did other ways of adding FinBERT agree?

| Prespecified comparison | Price model | Model with FinBERT | Result |
|---|---:|---:|---|
| Learned correction to the frozen price LSTM | 201.247 bp | **201.222 bp** | Lower return RMSE with sentiment |
| Annual regression on the LSTM's internal representation | **201.189 bp** | 201.201 bp | Lower return RMSE with price inputs alone |
| LSTM trained to classify next-day outperformance | **50.808%** | 50.803% | FinBERT corrected 30 price-model errors and introduced 31 |

The strongest price-only model on the 29 stocks had lower error than the sentiment-corrected LSTM. In the correction experiment, both compressed and full 768-dimensional FinBERT embeddings produced about 201.244 bp of RMSE, above the count control's 201.230 bp. The classifier predicted outperformance on fewer than 1% of stock-days. Always predicting that a stock would fail to beat SPY scored 50.879%. The earlier 2022–2023 test also favored the original price LSTM (175.518 bp) over the LSTM with headline embeddings (175.561 bp). [Return correction](mean_results/README.md) · [Direction experiment](DIRECTION_RESULTS.md)

Two further tests used the 12 additional companies. Applying a sentiment adjustment only when headline signals passed a confidence threshold increased error from 167.328 to 167.512 bp against the same model and threshold without signed sentiment. Recalibrating each LSTM’s output gave the embedding model a small advantage over the equally recalibrated price model (167.038 vs. 167.060 bp). Setting the embedding inputs to zero improved the same model slightly further (167.036 bp). None of the three external methods showed a statistically reliable gain over its matched news-content control. [All external comparisons](external/results/combined_comparisons.csv) · [Confidence threshold results](gated_results/README.md) · [Recalibrated sequence results](SEQUENCE_RESULTS.md)

## Did the actual headline language contribute?

In a follow-up check we kept the sentiment-corrected model, its weights, stock prices and article counts fixed. For example, a company with three headlines still had three. We replaced its sentiment inputs with their training averages, so the model could no longer distinguish that day’s tone. This raised RMSE from **201.222 to 201.230 bp**. We also swapped sentiment between companies on the same date with equal headline counts. Of 999 shuffled histories, 172 matched or beat the actual assignment. These checks show that sentiment affected forecasts, but offer limited evidence that matching headlines to the right company reliably improves accuracy. We designed this check after seeing the primary return results. [Diagnostic protocol](ATTRIBUTION.md) · [All shuffle results](attribution/draws.csv)

All three main comparisons use the same 29 stocks and 730 forecast dates, from January 2, 2024 through November 27, 2026, with final outcomes on November 30. Model choices used outcomes available before 2024. The portfolio project had already examined market returns over these dates, and the news archive was collected retrospectively. The figures measure forecast accuracy on this panel. [Study design](PROTOCOL.md) · [How to reproduce the results](REPRODUCE.md)
