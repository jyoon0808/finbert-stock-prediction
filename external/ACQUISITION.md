# External input panel

The twelve issuer names, their title aliases, the outcome cutoff and the source rules are fixed in `acquisition_plan.json` and `PROTOCOL.md`. This is a same-calendar transfer to previously unseen companies. Yahoo Finance supplied adjusted closes and volumes, including the SPY benchmark. Google News US English RSS supplied timestamped financial headlines from the same twenty publisher domains used for the primary study. Searches were performed retrospectively. All eligible issuer-days enter evaluation, including those with zero qualifying headlines.

`data.npz` contains daily numerical price, volume, next-session stock-minus-SPY target, article count, mean FinBERT probabilities and source-availability fields. Its `date` axis contains signal-close dates, and `label_date` gives the next session when the target was observed. Issuer columns follow the sorted `ticker` axis and exclude SPY. The polarity axis is positive, negative, neutral. Zero count with `source_available=True` means the completed searches retrieved zero eligible titles. Missing sources are identified separately. The first eligible origin is January 2, 2024, with an outcome on January 3. The final origin is December 30, 2025, with an outcome on December 31. August–December 2023 observations supply feature history.

`dense.npz` supplies the optional frozen dense-LSTM replay. Each row has a 768-component mean final-layer CLS vector. Its integer `news_day` and `news_stock` indices address the corresponding axes in `data.npz`; rows are sorted by date, then stock. The dense and polarity features come from the same FinBERT pass over exactly the same eligible articles.

For offline evaluation, use the two archived numerical files. To regenerate from retained receipts or take a fresh snapshot, use the cached pinned encoder and run the following commands in this directory. The original raw receipts and article text remain in the local user's cache. A later retrieval can return different search results.

```powershell
python acquisition.py
python encode_polarity.py
python build_panel.py
```

The encoder uses the original pinned ProsusAI/finbert weights and Intel OpenVINO environment. The original collector and frozen encoder are bundled unchanged under `sources/`. Price features and targets use the bundled `../prepare_data.py`. The calendar check reads the original study's dates from the bundled `../data/panel.npz`. `access_probe.json`, `price_receipts.csv`, and `news_receipts.csv` record source URLs, statuses and response hashes. `issuer_coverage.csv` counts eligible articles and headline-bearing evaluation days for each issuer. `data_provenance.json` records date boundaries and file hashes.
