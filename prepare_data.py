"""Build the offline next-session panel from the three original research snapshots.

Usage: python prepare_data.py --source-root /path/to/finbert-stock-prediction
The model experiments consume data/panel.npz directly and need no raw news.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PRICE_PATH = "path2/data/prices_through_2026.csv.gz"
TICKERS = sorted("AAPL MSFT AMZN NVDA GOOGL TSLA JPM BAC GS XOM CVX JNJ PFE UNH WMT "
                 "COST PG KO PEP HD DIS NFLX INTC AMD CSCO ORCL BA CAT T".split())
SEGMENTS = [
    ("path1/data", "finbert_daily", "news.csv.gz", "2015-01-02", "2023-12-29"),
    ("path2/data", "finbert_extension", "news_extension.csv.gz", "2024-01-02", "2025-12-31"),
    ("path2/data/replication", "finbert_2026", "news_2026.csv.gz", "2026-01-02", "2026-11-30"),
]
FEATURES = ("ret", "ar", "dvol", "vol10")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quotes(path):
    table = pd.read_csv(path, parse_dates=["date"], float_precision="round_trip")
    close = table.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    volume = table.pivot(index="date", columns="ticker", values="volume").reindex_like(close)
    if (set(close.columns) != set(TICKERS + ["SPY"]) or not np.isfinite(close).all().all()
            or not (close > 0).all().all() or not np.isfinite(volume).all().all()
            or not (volume >= 0).all().all() or not (volume % 1 == 0).all().all()):
        raise ValueError("Incomplete or invalid stock or benchmark prices and volumes")
    return close, volume


def price_data(close, volume):
    returns = close.pct_change(fill_method=None)
    stock_returns = returns[TICKERS]
    abnormal = stock_returns.sub(returns.SPY, axis=0)
    values = [stock_returns, abnormal, np.log1p(volume[TICKERS]).diff(),
              stock_returns.rolling(10, min_periods=10).std(ddof=1)]
    dates = close.index.strftime("%Y-%m-%d").to_numpy(dtype="U10")
    data = dict(date=dates, ticker=np.asarray(TICKERS), label_date=np.r_[dates[1:], [""]],
                price=np.stack([v.to_numpy() for v in values], axis=-1).astype(np.float32),
                price_names=np.asarray(FEATURES), target=abnormal.shift(-1).to_numpy(),
                adj_close=close[TICKERS].to_numpy(), spy_close=close.SPY.to_numpy(),
                volume=volume[TICKERS].to_numpy(np.int64))
    target = data["target"]
    manual = (data["adj_close"][1:] / data["adj_close"][:-1]
              - (data["spy_close"][1:] / data["spy_close"][:-1])[:, None])
    np.testing.assert_allclose(target[:-1], manual, rtol=0., atol=3e-16)
    if not np.isnan(target[-1]).all() or not np.isfinite(data["price"][10:]).all():
        raise ValueError("Unexpected missing target or price-feature pattern")
    return data


def add_news(source, data):
    calendar = pd.Index(data["date"])
    stocks = pd.Index(TICKERS)
    shape = (len(calendar), len(stocks))
    counts = np.zeros(shape, dtype=np.int32)
    sentiment = np.zeros((*shape, 3), dtype=np.float32)
    all_rows, all_cols, vectors, provenance = [], [], [], []
    for folder, stem, filename, start, end in SEGMENTS:
        directory = source / folder
        numeric, news = directory / (stem + ".npz"), directory / filename
        meta = json.loads((directory / (stem + ".json")).read_text(encoding="utf-8"))
        if (sha(numeric) != meta["output_sha256"] or sha(news) != meta["input_sha256"]
                or meta["sentiment_columns"] != ["positive", "negative", "neutral"]
                or meta["revision"] != "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"):
            raise ValueError(f"Frozen headline or encoder provenance differs for {stem}")
        with np.load(numeric, allow_pickle=False) as archive:
            when, who = archive["date"], archive["ticker"]
            rows, cols = calendar.get_indexer(when), stocks.get_indexer(who)
            size = archive["n_articles"]
            emb, probs = archive["embedding"], archive["sentiment"]
        if (np.any(rows < 0) or np.any(cols < 0) or np.any(when < start) or np.any(when > end)
                or (size < 1).any() or not np.issubdtype(size.dtype, np.integer)
                or len(set(zip(rows, cols))) != len(rows) or counts[rows, cols].any()
                or emb.shape != (len(rows), 768) or not np.isfinite(emb).all()
                or probs.shape != (len(rows), 3) or not np.isfinite(probs).all()
                or probs.min() < 0 or probs.max() > 1):
            raise ValueError(f"Invalid or duplicate daily embedding in {stem}")
        np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=0, atol=.002)
        # Verify every archived headline against the trading calendar and every
        # stock-day count against the precomputed FinBERT vectors.
        text = pd.read_csv(news, usecols=["ticker", "date", "published", "availability_date"])
        utc = pd.to_datetime(text.published, utc=True, format="mixed").dt.strftime("%Y-%m-%d")
        effective = text.availability_date.to_numpy()
        positions = calendar.searchsorted(effective, side="right")
        if ((effective < utc.to_numpy()).any() or (positions >= len(calendar)).any()
                or not np.array_equal(calendar[positions], text.date)):
            raise ValueError(f"Noncausal stored headline assignment in {filename}")
        expected = text.groupby(["date", "ticker"]).size().sort_index()
        encoded = pd.Series(size, index=pd.MultiIndex.from_arrays([when, who])).sort_index()
        pd.testing.assert_series_equal(expected, encoded, check_names=False, check_dtype=False)
        counts[rows, cols], sentiment[rows, cols] = size, probs
        all_rows.append(rows)
        all_cols.append(cols)
        vectors.append(emb)
        provenance.append(dict(file=f"{folder}/{stem}.npz", sha256=meta["output_sha256"],
                               news_file=f"{folder}/{filename}", news_sha256=meta["input_sha256"],
                               first_session=start, last_session=end, titles_linked=int(size.sum()),
                               observed_stock_days=len(rows), model=meta["model"], revision=meta["revision"],
                               precision=meta["precision"], pooling=meta["pooling"]))
    rows, cols = np.concatenate(all_rows), np.concatenate(all_cols)
    order = np.lexsort((cols, rows))
    data.update(count=counts, sentiment=sentiment,
                sentiment_names=np.asarray(["positive", "negative", "neutral"]),
                news_day=rows[order].astype(np.int32), news_stock=cols[order].astype(np.int32),
                embedding=np.concatenate(vectors)[order].astype(np.float32, copy=False))
    return provenance


def historical_parity(source, current, current_close):
    comparisons = []
    for name in ["path1/data/prices.csv.gz", "path2/data/prices.csv.gz"]:
        old_close, old_volume = quotes(source / name)
        previous = price_data(old_close, old_volume)
        n = len(old_close)
        np.testing.assert_array_equal(previous["date"], current["date"][:n])
        np.testing.assert_array_equal(previous["volume"], current["volume"][:n])
        diffs = np.abs(previous["price"].astype(float) - current["price"][:n])
        deltas = np.abs(previous["target"][:-1] - current["target"][:n-1])
        per_feature = dict(zip(FEATURES, np.nanmax(diffs, axis=(0, 1)).tolist()))
        comparisons.append(dict(file=name, sha256=sha(source / name), overlap_sessions=n,
                                changed_volume_cells=0, max_abs_feature_difference=per_feature,
                                max_abs_target_difference=float(deltas.max()),
                                max_abs_adjusted_return_revision=float(
                                    (current_close.iloc[:n].pct_change() - old_close.pct_change()).abs().max().max())))
        if name.startswith("path1/"):
            archive = pd.read_csv(source / "path1/data/panel.csv.gz", float_precision="round_trip")
            for i, key in enumerate((*FEATURES, "y_ar")):
                ref = archive.pivot(index="date", columns="ticker", values=key)
                np.testing.assert_array_equal(ref.index, previous["date"])
                vals = previous["price"][:, :, i] if i < 4 else previous["target"]
                np.testing.assert_allclose(vals, ref[TICKERS].to_numpy(), atol=1e-12, rtol=7e-8)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, default=HERE / "data")
    args = parser.parse_args()
    source, out = args.source_root, args.output
    path = source / PRICE_PATH
    reference = json.loads((source / "path2/data/replication_price_provenance.json").read_text())
    if sha(path) != reference["prices_sha256"]:
        raise ValueError("Price snapshot digest differs")
    close, volume = quotes(path)
    data = price_data(close, volume)
    dates = data["date"]
    if (len(dates), dates[0], dates[-1]) != (2995, "2015-01-02", "2026-11-30"):
        raise ValueError("Unexpected price calendar")
    news = add_news(source, data)
    comparisons = historical_parity(source, data, close)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "panel.new.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(out / "panel.npz")
    annual = {}
    for year in np.unique(dates.astype("U4")):
        sel = np.char.startswith(dates, year)
        observed = data["count"][sel]
        annual[str(year)] = dict(sessions=int(sel.sum()), labeled_sessions=int(
            (sel & (data["label_date"] != "")).sum()), stock_days_with_news=int((observed > 0).sum()),
            article_associations=int(observed.sum()), firms_with_news=int((observed.sum(axis=0)>0).sum()))
    metadata = dict(price_file=PRICE_PATH, price_sha256=reference["prices_sha256"],
                    provider=reference["source"], calendar=reference["calendar"], news_segments=news,
                    sessions=len(dates), firms=len(TICKERS), features=list(FEATURES),
                    first_signal=str(dates[0]), last_labeled_signal=str(dates[-2]), last_label=str(dates[-1]),
                    annual=annual, historical_price_vintages=comparisons,
                    timing="Every included headline has an encoded count and maps to the first SPY "
                           "session strictly after its recorded UTC availability date. Historical publication "
                           "timing and retrospective search completeness remain uncertain.",
                    corpus="FNSPID/Nasdaq through 2023; English US Google News RSS for 20 frozen financial "
                           "publisher domains from 2024 through November 2026.",
                    panel_sha256=sha(out / "panel.npz"), panel_bytes=(out / "panel.npz").stat().st_size)
    (out / "provenance.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"{out / 'panel.npz'} | {len(dates)} sessions | {len(data['embedding'])} observed stock-days | "
          f"{metadata['panel_sha256']}", flush=True)


if __name__ == "__main__":
    main()
