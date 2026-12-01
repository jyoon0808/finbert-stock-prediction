"""Collect a dated snapshot of financial headlines indexed by Google News RSS.

This is a retrospective search sample. A missing row means the fixed search
did not retrieve a qualifying title for that stock and session. The raw RSS
cache preserves the search snapshot because result sets can change over time.
"""

from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CACHE = DATA / "rss_financial_cache"
PUBLISHERS = {
    "apnews.com", "barrons.com", "benzinga.com", "bloomberg.com", "businessinsider.com",
    "cnbc.com", "finance.yahoo.com", "fool.com", "ft.com", "investing.com",
    "investopedia.com", "investors.com", "kiplinger.com", "marketwatch.com",
    "morningstar.com", "nasdaq.com", "reuters.com", "seekingalpha.com", "thestreet.com",
    "wsj.com",
}
# Literal issuer names avoid common-word ticker collisions (T, CAT, BA, etc.).
ISSUERS = {
    "AAPL": ("Apple",), "MSFT": ("Microsoft",), "AMZN": ("Amazon",),
    "NVDA": ("Nvidia",), "GOOGL": ("Alphabet", "Google"), "TSLA": ("Tesla",),
    "JPM": ("JPMorgan", "JP Morgan"), "BAC": ("Bank of America",),
    "GS": ("Goldman Sachs",), "XOM": ("Exxon", "ExxonMobil"), "CVX": ("Chevron",),
    "JNJ": ("Johnson & Johnson",), "PFE": ("Pfizer",), "UNH": ("UnitedHealth", "UnitedHealthcare"),
    "WMT": ("Walmart",), "COST": ("Costco",), "PG": ("Procter & Gamble",),
    "KO": ("Coca-Cola",), "PEP": ("PepsiCo", "Pepsi"), "HD": ("Home Depot",),
    "DIS": ("Disney",), "NFLX": ("Netflix",), "INTC": ("Intel",),
    "AMD": ("Advanced Micro Devices", "AMD"), "CSCO": ("Cisco",),
    "ORCL": ("Oracle",), "BA": ("Boeing",), "CAT": ("Caterpillar",), "T": ("AT&T",),
}
ROUNDUPS = re.compile(r"^(?:After[- ]Hours |Pre-Market )?(?:Most Active|Earnings Report|Stock Market News|Company News)\b.*\bfor\b", re.I)


def get_month(task):
    ticker, start, end = task
    name = ISSUERS[ticker][0]
    query = f'intitle:"{name}" stock after:{(start-pd.Timedelta(days=1)).date()} before:{end.date()}'
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    # Cache each successful query. Empty RSS feeds are valid observations.
    cache = CACHE / f"{start.date()}_{ticker}.xml"
    if not cache.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=25) as response:
                    content = response.read()
                if ET.fromstring(content).tag != "rss":
                    raise ValueError(f"Invalid RSS document for {ticker} {start}")
                cache.write_bytes(content)
                break
            except (OSError, ValueError, ET.ParseError):
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
    response = cache.read_bytes()
    items = ET.fromstring(response).findall("./channel/item")
    rows = []
    names = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in ISSUERS[ticker]) + r")(?!\w)", re.I)
    symbol = re.compile(r"(?<!\w)" + ticker + r"(?!\w)") if len(ticker) >= 3 else None
    for item in items:
        source = item.find("source")
        host = "" if source is None else (urllib.parse.urlparse(source.get("url","")).hostname or "")
        if not any(host == d or host.endswith("." + d) for d in PUBLISHERS):
            continue
        title = html.unescape(item.findtext("title", "")).removesuffix(f" - {source.text}").strip()
        # Longer plain ticker abbreviations are accepted only in financial context
        # via an explicit parenthesized symbol or an issuer name.
        ticker_tag = symbol and re.search(r"\((?:(?:NASDAQ|NYSE)\s*:\s*)?" + ticker + r"\)", title, re.I)
        if not (names.search(title) or ticker_tag) or ROUNDUPS.match(title):
            continue
        stamp = pd.Timestamp(parsedate_to_datetime(item.findtext("pubDate"))).tz_convert("UTC")
        day = stamp.tz_localize(None).normalize()
        if not start <= day < end:
            continue
        rows.append((ticker, title, stamp.isoformat(), day.strftime("%Y-%m-%d"),
                     item.findtext("link",""), source.text, url))
    info = dict(ticker=ticker, start=str(start.date()), end_exclusive=str(end.date()),
                rss_hits=len(items), accepted=len(rows), query_url=url,
                snapshot_sha256=hashlib.sha256(response).hexdigest())
    return rows, info


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    periods = pd.date_range("2024-01-01", "2026-01-01", freq="MS").tolist()
    periods = [pd.Timestamp("2023-12-29")] + periods
    tasks = [(s, a, b) for a, b in zip(periods, periods[1:]) for s in ISSUERS]
    records, queries = [], []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i, (rows, query) in enumerate(workers.map(get_month, tasks), 1):
            records.extend(rows)
            queries.append(query)
            if i % len(ISSUERS) == 0:
                print(f"{query['start']} complete; {len(records):,} qualifying ticker/headlines", flush=True)
    news = pd.DataFrame(records, columns=["ticker","title","published","availability_date",
                                          "source_url","publisher","query_url"])
    prices = pd.read_csv(DATA / "prices.csv.gz", usecols=["date","ticker"], dtype=str)
    sessions = pd.Index(prices[prices.ticker.eq("SPY")].date.unique()).sort_values()
    idx = sessions.searchsorted(news.availability_date, side="right")
    news = news[idx < len(sessions)].copy()
    news["date"] = sessions[idx[idx < len(sessions)]]
    news = news[news.date.between("2024-01-01","2025-12-31")].sort_values(
        ["ticker","date","published","title","source_url"]).drop_duplicates(["ticker","date","title"])
    news.to_csv(DATA / "news_extension.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    pd.DataFrame(queries).to_csv(DATA / "news_query_audit.csv.gz", index=False,
                                compression={"method":"gzip","mtime":0})
    meta = dict(source="Google News RSS, US English edition, financial publisher whitelist",
                accepted_publisher_domains=sorted(PUBLISHERS),
                query_count=len(queries), query_granularity="issuer and calendar month",
                selection="Issuer alias or parenthesized ticker in headline; same-session duplicates and selected roundups removed; all retained titles encoded",
                availability="First SPY trading session strictly after the RSS UTC calendar date",
                snapshot_note="Search index retrieved retrospectively. It is incomplete and results can change. Recorded GMT times may reflect date-only indexing.",
                rows=len(news), distinct_titles=int(news.title.nunique()),
                covered_stock_days=len(news[["ticker","date"]].drop_duplicates()),
                covered_tickers=int(news.ticker.nunique()),
                earliest_signal=news.date.min(), latest_signal=news.date.max(),
                years={str(y):int(n) for y,n in news.groupby(news.date.str[:4]).size().items()},
                news_sha256=hashlib.sha256((DATA/"news_extension.csv.gz").read_bytes()).hexdigest())
    (DATA / "news_provenance.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    # Every month for every issuer must have a completed RSS query, and every
    # calendar month in the extension must contain accepted, dated headlines.
    expected = set(pd.period_range("2024-01","2025-12",freq="M").astype(str))
    if set(news.date.str[:7]) != expected or len(queries) != len(ISSUERS) * 25:
        raise ValueError("Incomplete source coverage; inspect the monthly query audit")
    coverage = dict(feed_intervals=[["2024-01-01","2025-12-31"]],
                    definition="All dated issuer-month RSS queries completed; missing ticker/date means no retrieved eligible headline. Retrospective search is not exhaustive.",
                    news_sha256=meta["news_sha256"])
    (DATA / "extension_coverage.json").write_text(json.dumps(coverage,indent=2),encoding="utf-8")
    print(meta, flush=True)


if __name__ == "__main__":
    main()
