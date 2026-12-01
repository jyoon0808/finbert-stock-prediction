# Shared price and news panel

`panel.npz` is a local, numeric snapshot. Load it with `np.load(path, allow_pickle=False)`. It contains 2,995 SPY trading sessions from January 2, 2015 through November 30, 2026 and the study's fixed set of 29 stocks. The separate SPY series supplies the benchmark. Rows align to the close of the date shown. Within each session, stocks appear in alphabetical ticker order.

| Arrays | Contents |
| --- | --- |
| `date`, `ticker`, `label_date` | ISO signal-session dates, stock symbols and the corresponding next-session outcome dates. The final signal has an empty outcome date. |
| `price[T,S,4]`, `price_names` | Adjusted close daily simple return, daily return minus SPY, one-session change in log(1 + share volume), and trailing 10-session sample standard deviation of the stock return using nine degrees of freedom. Warm-up cells contain NaN. |
| `target[T,S]` | Next-session stock return minus next-session SPY return in decimal units. The final row contains NaN. |
| `adj_close[T,S]`, `spy_close[T]`, `volume[T,S]` | The adjusted stock closes, adjusted SPY close and reported stock share volumes used to construct the return features. |
| `count[T,S]`, `sentiment[T,S,3]`, `sentiment_names` | Retained issuer-linked article counts and their average positive, negative and neutral FinBERT probabilities. A stock-day with zero articles has three zeros. |
| `news_day[N]`, `news_stock[N]`, `embedding[N,768]` | Sparse day and stock indices with the daily arithmetic-mean last-layer headline CLS vector. Each index pair occurs once. Pairs are sorted by session and ticker. |

The holdout contains 730 labeled sessions and 21,170 stock-days. Its first forecast uses the January 2, 2024 close; its last uses the November 27, 2026 close and matures on November 30. Fit future folds only on examples whose outcome date precedes the fold start. For the January 2024 refit, the latest such decision is December 28, 2023. The December 29 decision matures January 2.

## Source checks

The price file contains a single adjusted 2015–2026 history per symbol from Yahoo Finance. The builder verifies its published research-snapshot hash, compares vintage overlap against both earlier price snapshots and reproduces the original 2015–2023 features and labels when given that earlier snapshot. On 2015–2023 overlap, the largest revision to an individual next-day abnormal return was 0.01765 basis points. Reported volumes agreed exactly. See `provenance.json` for source hashes, annual coverage and revisions.

Three archived ProsusAI/finbert outputs supply the features, all at revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`. The builder matches all 185,100 issuer–headline associations to the 40,144 observed stock-days, checks each timing assignment against the SPY calendar and verifies the headline and numeric archive hashes. A story enters on the first SPY session strictly after its recorded UTC availability date. The FNSPID preparation also delays entries when a nearby later publication date appears in the Nasdaq URL. The models train their own PCA transformations on permitted earlier observations.

FNSPID/Nasdaq supplies the 2015–2023 headlines. From January 2024 the fixed issuer queries draw from the retrospective English US Google News RSS index for 20 financial publisher domains. An empty cell indicates that the retrieval rules found no eligible story. The original publisher audit verified timestamps for 5 of 15 sampled older stories and 6 of 8 stories from 2024–2025. Those 11 were public before their assigned signal closes. For 2026, the archive audit checked all 348 stored RSS responses. These checks do not establish what a live subscriber would have retrieved. The fixed-stock universe and later adjusted price vintages also limit historical generalization.

Same-day retrieved news is present on 4,482 of 14,558 eligible stock-days in 2024–25 (30.79%) and 4,057 of 6,612 in January–November 2026 (61.36%). Each of the 730 sessions has some retrieved news. Pre-2024 issuer coverage varies by year. In 2023 the archive has at least one retained story for 19 of the 29 stocks.

To regenerate the snapshot in a separate package, run `python prepare_data.py --source-root /path/to/finbert-stock-prediction`. The source checkout must include its archived price, headline and daily FinBERT files under `path1/data` and `path2/data`. All forecasting and evaluation scripts can use the bundled panel directly.
