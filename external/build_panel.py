"""Create the frozen transfer-model input using the two completed acquisition ledgers.

Raw responses and headline text stay outside the study. This command requires
the archived stock/benchmark responses and daily polarity features in the private
cache. All price and target transforms call the identical primary-study function.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from acquisition import CACHE, HERE, PLAN, iso_session, saved_at, sha
sys.path.insert(0, str(HERE.parent))
import prepare_data as primary


def main():
    encoder = json.loads((HERE / "encoder_provenance.json").read_text(encoding="utf-8"))
    for key, filename in (("input_sha256","news.csv.gz"),("output_sha256","polarity.npz"),
                          ("dense_output_sha256","dense.npz")):
        if encoder[key] != sha(CACHE / filename):
            raise ValueError(f"Changed encoder input or output: {filename}")
    if (encoder["revision"]!="0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
            or encoder["weights_sha256"]!="e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00"
            or encoder["sentiment_columns"]!=["positive","negative","neutral"]
            or encoder["original_encoder_sha256"]!=sha(HERE / "sources" / "encode_finbert.py")):
        raise ValueError("Provenance differs from the primary-study encoder")
    quotes = pd.read_csv(HERE / "price_receipts.csv")
    if set(quotes.ticker) != set(PLAN["issuers"]) | {"SPY"} or not quotes.status.eq("ok").all():
        raise ValueError("Price-source failures require disclosure before building a partial panel")
    pieces = []
    for receipt in quotes.itertuples():
        path = CACHE / f"{receipt.ticker}.json"
        if sha(path) != receipt.receipt_sha256:
            raise ValueError(f"Changed price receipt for {receipt.ticker}")
        record = json.loads(path.read_bytes())["chart"]["result"][0]
        pieces.append(pd.DataFrame(
            {"ticker": receipt.ticker, "date": pd.to_datetime(iso_session(record)),
             "adj_close": record["indicators"]["adjclose"][0]["adjclose"],
             "volume": record["indicators"]["quote"][0]["volume"]}))
    all_quotes = pd.concat(pieces, ignore_index=True)
    close = all_quotes.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    volume = all_quotes.pivot(index="date", columns="ticker", values="volume").reindex_like(close)
    if not (np.isfinite(close).all().all() and close.gt(0).all().all() and
            np.isfinite(volume).all().all() and volume.ge(0).all().all() and (volume%1==0).all().all()):
        raise ValueError("At least one issuer has missing or invalid quotes")
    primary.TICKERS = sorted(PLAN["issuers"])
    d = primary.price_data(close, volume)
    dates = pd.Index(d["date"])
    stocks = pd.Index(d["ticker"])
    with np.load(HERE.parent / "data" / "panel.npz", allow_pickle=False) as ref:
        primary_dates = ref["date"]
    expected = primary_dates[(primary_dates>=PLAN["price_start"]) & (primary_dates<PLAN["end_exclusive"])]
    if dates.tolist() != expected.tolist():
        raise ValueError("New exchange calendar differs from the original XNYS-aligned panel")
    queries = pd.read_csv(HERE / "news_receipts.csv", dtype={"start":str})
    months = pd.date_range(PLAN["publication_start"], PLAN["end_exclusive"],freq="MS")[:-1]
    pairs = pd.MultiIndex.from_product([stocks, months.strftime("%Y-%m-%d")], names=["ticker","start"])
    indexed = queries.set_index(["ticker","start"])
    if not indexed.index.is_unique or set(indexed.index) != set(pairs):
        raise ValueError("Incomplete query status ledger")
    for q in queries[queries.status.eq("ok")].itertuples():
        if sha(CACHE / f"{q.start}_{q.ticker}.xml") != q.snapshot_sha256:
            raise ValueError(f"Changed RSS receipt {q.ticker} {q.start}")
    if "saved_utc" not in queries:
        queries["saved_utc"] = [saved_at(CACHE / f"{q.start}_{q.ticker}.xml")
                                if q.status == "ok" else "" for q in queries.itertuples()]
        queries.to_csv(HERE / "news_receipts.csv", index=False)
    if "saved_utc" not in quotes:
        quotes["saved_utc"] = [saved_at(CACHE / f"{q.ticker}.json") for q in quotes.itertuples()]
        quotes.to_csv(HERE / "price_receipts.csv", index=False)
    ok = indexed.status.eq("ok")
    source = np.zeros((len(dates),len(stocks)), dtype=bool)
    for i in range(1,len(dates)):
        eligible = pd.period_range(dates[i-1], pd.Timestamp(dates[i])-pd.Timedelta(days=1), freq="M")
        for s,t in enumerate(stocks):
            source[i,s] = all(ok[(t,str(m.start_time.date()))] for m in eligible)
    # The first partial lookback is explicitly unavailable because July was outside scope.
    count = np.zeros(source.shape, dtype=np.int32)
    probs = np.zeros((*source.shape,3), dtype=np.float32)
    with np.load(CACHE / "polarity.npz", allow_pickle=False) as p:
        row, col = dates.get_indexer(p["date"]), stocks.get_indexer(p["ticker"])
        n, sentiment = p["n_articles"],p["sentiment"]
        if ((row < 0).any() or (col < 0).any() or len(set(zip(row,col))) != len(n)
                or not (n>0).all() or not (np.isfinite(sentiment).all() and (sentiment>=0).all())):
            raise ValueError("Invalid encoded group/dates")
        np.testing.assert_allclose(sentiment.sum(1), 1, atol=1e-5, rtol=0)
        count[row,col], probs[row,col] = n,sentiment
    # Independent title-level checks for counts and conservative release timing.
    news = pd.read_csv(CACHE / "news.csv.gz", usecols=["ticker","date","published","availability_date","title"],
                       keep_default_na=False, dtype=str)
    publication = pd.to_datetime(news.published, utc=True, format="mixed").dt.strftime("%Y-%m-%d")
    if (publication.tolist()!=news.availability_date.tolist() or
            not np.array_equal(dates[dates.searchsorted(publication,side="right")],news.date) or
            news.duplicated(["ticker","date","title"]).any()):
        raise ValueError("Duplicate headlines or an incorrect release-to-close mapping")
    actual = pd.crosstab(news.date,news.ticker).reindex(index=dates,columns=stocks,fill_value=0).to_numpy()
    np.testing.assert_array_equal(actual, count)
    count[~source] = -1
    probs[~source] = np.nan
    d.update(count=count, sentiment=probs, source_available=source,
             sentiment_names=np.array(["positive","negative","neutral"]))
    idx = (d["date"]>=PLAN["evaluation_first_origin"]) & (d["date"]<=PLAN["evaluation_last_origin"])
    if not source[idx].all() or not source[np.flatnonzero(idx)[0]-63:np.flatnonzero(idx)[0]].all():
        raise ValueError("A partial evaluation scope requires separate reporting")
    if not np.isfinite(d["target"][idx]).all() or not np.isfinite(d["price"][idx]).all():
        raise ValueError("Non-finite prices or targets during evaluation")
    # The very first close has a pre-study source partition. Exclude that
    # warmup-only session from all serialized chronological arrays.
    for key in ("date", "label_date", "price", "target", "adj_close", "spy_close",
                "volume", "count", "sentiment", "source_available"):
        d[key] = d[key][1:]
    tmp = HERE / "data.tmp.npz"
    np.savez_compressed(tmp, **d)
    output = HERE / "data.npz"
    # The optional frozen dense-LSTM replay consumes the very same headlines.
    # Keep its wider features separate from the polarity-only transfer input.
    with np.load(CACHE / "dense.npz", allow_pickle=False) as raw_dense:
        dense_days = pd.Index(d["date"]).get_indexer(raw_dense["date"])
        dense_stocks = stocks.get_indexer(raw_dense["ticker"])
        emb = raw_dense["embedding"]
        if (dense_days.min() < 0 or dense_stocks.min() < 0
                or emb.shape != (len(row),768) or not np.isfinite(emb).all()
                or not np.array_equal(row-1, dense_days) or not np.array_equal(col, dense_stocks)
                or not np.array_equal(n, raw_dense["n_articles"])):
            raise ValueError("Unmatched daily dense and polarity rows")
        order = np.lexsort((dense_stocks,dense_days))
        dense_path = HERE / "dense.npz"
        dense_tmp = HERE / "dense.tmp.npz"
        np.savez_compressed(dense_tmp,news_day=dense_days[order].astype(np.int32),
                            news_stock=dense_stocks[order].astype(np.int32),
                            embedding=emb[order].astype(np.float32))
        dense_tmp.replace(dense_path)
    tmp.replace(output)
    by_issuer = []
    for j,ticker in enumerate(stocks):
        by_issuer.append(dict(ticker=ticker, expected_queries=len(months),
            completed_queries=int(ok.loc[ticker].sum()), retrieved_before_filter=int(queries.loc[
                queries.ticker.eq(ticker),"rss_hits"].sum()),
            retained_all_sessions=int(count[:,j].clip(0).sum()), retained_evaluation=int(count[idx,j].sum()),
            evaluation_days=int(idx.sum()), evaluation_days_with_titles=int((count[idx,j]>0).sum()),
            evaluation_unavailable=int((~source[idx,j]).sum())))
    pd.DataFrame(by_issuer).to_csv(HERE / "issuer_coverage.csv", index=False)
    info = dict(
        source="Retrospective issuer-matched US-English Google News RSS and Yahoo adjusted charts",
        locked_acquisition_plan=sha(HERE / "acquisition_plan.json"), protocol_sha256=sha(HERE / "PROTOCOL.md"),
        access_probe_sha256=sha(HERE / "access_probe.json"),
        original_news_collector_sha256=sha(HERE / "sources" / "prepare_news.py"),
        original_encoder_sha256=sha(HERE / "sources" / "encode_finbert.py"),
        reference_calendar_sha256=hashlib.sha256("\n".join(expected).encode()).hexdigest(),
        original_price_features_sha256=sha(HERE.parent / "prepare_data.py"),
        price_receipts_sha256=sha(HERE / "price_receipts.csv"), news_receipts_sha256=sha(HERE / "news_receipts.csv"),
        input_news_sha256=sha(CACHE / "news.csv.gz"), encoder_metadata_sha256=sha(HERE / "encoder_provenance.json"),
        polarity_sha256=sha(CACHE / "polarity.npz"), output_sha256=sha(output),
        dense_encoder_output_sha256=sha(CACHE / "dense.npz"), dense_output_sha256=sha(dense_path),
        dates=[str(d["date"][0]),str(d["date"][-1])], evaluation_dates=list(dates[idx][[0,-1]]),
        outcome_dates=list(d["label_date"][idx[1:]][[0,-1]]), shape=list(d["count"].shape),
        tickers=stocks.tolist(), requested_issuer_months=len(pairs), completed_issuer_months=int(ok.sum()),
        queries_reaching_100_item_feed_cap=int((queries.rss_hits>=100).sum()),
        headline_rows=len(news), issuer_sessions_with_headlines=int((count>0).sum()),
        evaluation_observations=int(idx.sum()*len(stocks)),
        evaluation_issuer_sessions_with_headlines=int((count[idx]>0).sum()),
        first_session_unobserved="August 1 2023 was excluded from the modeling arrays. July receipts were out of scope.",
        confidence_limitations=["Retrospective, incomplete and mutable search index, with publisher and issuer-name filtering.",
            "Some titles may be irrelevant, including foreign Merck articles or Visa homonyms.",
            "Receipt timestamps can be date-only; each title starts at the first strictly later XNYS session.",
            "Adjusted prices reflect the current vendor vintage. Both study cohorts share calendar dates and sources."])
    (HERE / "data_provenance.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Verified {len(stocks)} issuers, {len(queries)} queries and {info['evaluation_observations']} evaluation cells.")


if __name__ == "__main__":
    main()
