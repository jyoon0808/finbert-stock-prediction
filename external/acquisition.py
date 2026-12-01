"""Acquire the preregistered external issuer panel without consulting return outcomes.

The two providers are queried directly using the original research URLs. Raw receipts
and headlines stay in a private cache. The public ledgers contain counts and hashes.
Run 'python acquisition.py' and then 'python build_panel.py' after polarity encoding.
"""
import datetime as dt
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd


HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "finbert-path1" / "external_transfer"
PLAN = json.loads((HERE / "acquisition_plan.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE / "sources"))
import prepare_news as original


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def saved_at(path):
    return dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc).isoformat()


def get(url, path, agent, validate):
    """Save one complete valid HTTPS response and respect bounded server backoff."""
    if path.exists():
        validate(path.read_bytes())
        return
    req = urllib.request.Request(url, headers={"User-Agent": agent})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=35) as response:
                raw = response.read(3_000_001)
            if len(raw) > 3_000_000:
                raise ValueError("Unexpected response size")
            validate(raw)
            partial = path.with_suffix(".part")
            partial.write_bytes(raw)
            partial.replace(path)
            return
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            supplied = exc.headers.get("Retry-After", "")
            if supplied.isdigit():
                minimum = int(supplied)
            elif supplied:
                minimum = (parsedate_to_datetime(supplied) - dt.datetime.now(dt.timezone.utc)).total_seconds()
            else:
                minimum = 0
            delay = max(90 * (2 ** attempt), minimum)
            print(f"Temporary HTTP {exc.code}; waiting {delay:.0f}s", flush=True)
            time.sleep(delay)


def iso_session(result):
    times = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    return times.tz_convert("America/New_York").strftime("%Y-%m-%d")


def issuer_quote(ticker):
    start, end = (int(pd.Timestamp(PLAN[key], tz="UTC").timestamp())
                  for key in ("price_start", "end_exclusive"))
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?period1={start}&period2={end}&interval=1d")
    path = CACHE / f"{ticker}.json"
    def valid(b):
        result = json.loads(b)["chart"]["result"][0]
        if result["meta"]["symbol"] != ticker:
            raise ValueError("Unexpected symbol in finance chart")
    get(url, path, "Mozilla/5.0 (academic research)", valid)
    result = json.loads(path.read_bytes())["chart"]["result"][0]
    dates = iso_session(result)
    return dict(ticker=ticker, url=url, receipt_sha256=sha(path), first_session=dates[0],
                last_session=dates[-1], sessions=len(dates), status="ok", saved_utc=saved_at(path))


def valid_rss(b):
    if ET.fromstring(b).tag != "rss":
        raise ValueError("Provider did not return RSS")


def news_month(ticker, start, end):
    name = PLAN["issuers"][ticker][0]
    query = f'intitle:"{name}" stock after:{(start - pd.Timedelta(days=1)).date()} before:{end.date()}'
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    path = CACHE / f"{start.date()}_{ticker}.xml"
    if not path.exists():
        time.sleep(2)
    get(url, path, "Mozilla/5.0", valid_rss)
    records, audit = original.get_month((ticker, start, end))
    if audit["query_url"] != url or audit["snapshot_sha256"] != sha(path):
        raise ValueError("Collector differs from the original query")
    audit.update(status="ok", saved_utc=saved_at(path))
    return records, audit


def issue(msg):
    return str(msg).replace("\n", " ")[:400]


def write_csv(rows, name):
    path = HERE / name
    partial = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(partial, index=False)
    partial.replace(path)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    original.CACHE = CACHE
    original.ISSUERS = PLAN["issuers"]
    quotes = []
    for ticker in ["SPY", *PLAN["issuers"]]:
        try:
            quotes.append(issuer_quote(ticker))
        except Exception as exc:
            quotes.append(dict(ticker=ticker, status="failed", error=issue(exc)))
            write_csv(quotes, "price_receipts.csv")
            raise
    write_csv(quotes, "price_receipts.csv")
    sessions = pd.Index(iso_session(json.loads((CACHE / "SPY.json").read_bytes())["chart"]["result"][0]))
    if sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("Invalid SPY sessions")
    dates = pd.date_range(PLAN["publication_start"], PLAN["end_exclusive"], freq="MS")
    tasks = [(ticker,start,end) for start,end in zip(dates, dates[1:]) for ticker in PLAN["issuers"]]
    queries, records = [], []
    try:
        for ticker, start, end in tasks:
            rows, audit = news_month(ticker, start, end)
            queries.append(audit)
            records.extend(rows)
            if len(queries) % 12 == 0:
                write_csv(queries, "news_receipts.csv")
                print(f"Completed {len(queries)}/{len(tasks)} queries", flush=True)
    except Exception as exc:
        queries.append(dict(ticker=ticker, start=str(start.date()), end_exclusive=str(end.date()),
                            status="failed", error=issue(exc)))
        for t, a, b in tasks[len(queries):]:
            queries.append(dict(ticker=t, start=str(a.date()), end_exclusive=str(b.date()),
                                status="unattempted"))
        write_csv(queries, "news_receipts.csv")
        raise
    write_csv(queries, "news_receipts.csv")
    news = pd.DataFrame(records, columns=["ticker","title","published","availability_date",
                                          "source_url","publisher","query_url"])
    when = sessions.searchsorted(news.availability_date, side="right")
    news = news[when < len(sessions)].copy()
    news["date"] = sessions[when[when < len(sessions)]]
    news = news.sort_values(["ticker","date","published","title","source_url"]).drop_duplicates(
        ["ticker","date","title"])
    out = CACHE / "news.csv.gz"
    tmp = CACHE / "news.tmp"
    news.to_csv(tmp, index=False, compression={"method":"gzip","mtime":0})
    tmp.replace(out)
    print(f"Final input: {len(news)} issuer/headline observations", flush=True)


if __name__ == "__main__":
    main()

