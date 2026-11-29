"""Data collectors. Every record carries `available`: the earliest moment (UTC) the
public could see it. The 8:30 ET run uses only records with available < run time.

Runs inside GitHub Actions (the chat workspace has no route to these hosts).
"""

from __future__ import annotations

import datetime as dt
import email.utils
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

UA = {"User-Agent": "tenstock research (award-signal)"}
SEC_UA = {"User-Agent": os.environ.get("SEC_CONTACT") or "tenstock research", "Accept-Encoding": "identity"}
DATA = Path(__file__).resolve().parent / "data"


def get(url: str, headers: dict = UA, tries: int = 5, pause: float = 0.0) -> bytes:
    """GET with backoff on 429 and 5xx. www.sec.gov without a declared contact is not retried."""
    if "www.sec.gov" in url and not os.environ.get("SEC_CONTACT"):
        tries = 1
    for k in range(tries):
        try:
            if pause:
                time.sleep(pause)
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and k < tries - 1:
                time.sleep(min(60, 5 * 2 ** k))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if k < tries - 1:
                time.sleep(5 * 2 ** k)
                continue
            raise
    raise RuntimeError(url)


# ---------------------------------------------------------------- prices
def prices_yahoo(ticker: str, start: str = "2015-01-01") -> pd.DataFrame:
    """Daily open, close, volume (split-adjusted, dividends not folded in) and dividends by ex-date."""
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(time.time()) + 86400
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
           f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit")
    j = json.loads(get(url))["chart"]["result"][0]
    ts = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    q = j["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "volume": q["volume"]}, index=ts)
    df["dividend"] = 0.0
    for v in (j.get("events", {}).get("dividends") or {}).values():
        d = pd.Timestamp(v["date"], unit="s", tz="UTC").tz_convert("America/New_York").normalize().tz_localize(None)
        if d in df.index:
            df.loc[d, "dividend"] += float(v["amount"])
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close"])
    df.index.name = "date"
    return df


def prices_stooq(ticker: str) -> pd.DataFrame:
    raw = get(f"https://stooq.com/q/d/l/?s={ticker.lower().replace('.', '-')}.us&i=d")
    df = pd.read_csv(io.BytesIO(raw), parse_dates=["Date"]).rename(columns=str.lower).set_index("date")
    df["dividend"] = 0.0
    return df[["open", "close", "volume", "dividend"]]


def prices(ticker: str, start: str = "2015-01-01") -> pd.DataFrame:
    try:
        return prices_yahoo(ticker, start)
    except Exception:
        return prices_stooq(ticker).loc[start:]


# ---------------------------------------------------------------- FRED
def fred(series: str) -> pd.Series:
    raw = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}")
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = ["date", series]
    s = pd.to_numeric(df[series], errors="coerce")
    s.index = pd.to_datetime(df["date"])
    return s.dropna()


FRED_SERIES = ["DTB3", "DGS10", "DCOILWTICO", "VIXCLS", "BAMLH0A0HYM2", "DTWEXBGS"]


# ---------------------------------------------------------------- SEC
def sec_json(url: str) -> dict:
    return json.loads(get(url, SEC_UA, pause=0.12))


def ticker_map() -> pd.DataFrame:
    j = sec_json("https://www.sec.gov/files/company_tickers_exchange.json")
    return pd.DataFrame(j["data"], columns=j["fields"])


def filings(cik: int, forms=("8-K", "10-Q", "10-K", "4"), since: str = "2015-01-01") -> pd.DataFrame:
    """Filing index with SEC acceptance time (UTC) as the availability stamp."""
    j = sec_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    blocks = [j["filings"]["recent"]] + [sec_json(f"https://data.sec.gov/submissions/{f['name']}")
                                         for f in j["filings"].get("files", [])]
    rows = []
    for b in blocks:
        rows.append(pd.DataFrame({k: b[k] for k in ("accessionNumber", "form", "filingDate",
                                                     "acceptanceDateTime", "primaryDocument", "items")
                                  if k in b}))
    df = pd.concat(rows, ignore_index=True)
    df = df[df["form"].isin(forms) & (df["filingDate"] >= since)].copy()
    # acceptanceDateTime is Eastern time written with a Z suffix in SEC JSON
    acc = pd.to_datetime(df["acceptanceDateTime"].str.replace("Z", ""), errors="coerce")
    df["available"] = acc.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    df["cik"] = cik
    return df.drop_duplicates("accessionNumber")


def _strip(html: str) -> str:
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    txt = re.sub(r"(?s)<[^>]+>", " ", html)
    txt = re.sub(r"&nbsp;|&#160;", " ", txt)
    txt = re.sub(r"&amp;", "&", txt)
    return re.sub(r"\s+", " ", txt).strip()


def filing_text(cik: int, accession: str, primary: str, max_chars: int = 20_000) -> str:
    """Text of an 8-K's press-release exhibit (EX-99.x) when present, else the primary document."""
    acc = accession.replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}"
    try:
        idx = sec_json(f"{base}/index.json")
        names = [i["name"] for i in idx["directory"]["item"]]
        ex = [n for n in names if re.search(r"(?i)ex-?99", n) and n.lower().endswith((".htm", ".html", ".txt"))]
        doc = ex[0] if ex else primary
    except Exception:
        doc = primary
    return _strip(get(f"{base}/{doc}", SEC_UA, pause=0.12).decode("utf-8", "ignore"))[:max_chars]


def crossrefs(name: str, own_cik: int, start: str, end: str) -> pd.DataFrame:
    """Filings by other companies that mention `name` (EDGAR full-text search, 2001 onward).
    Available from the next morning: full-text search gives a filing date without a time."""
    rows, frm = [], 0
    q = urllib.parse.quote(f'"{name}"')
    while True:
        url = (f"https://efts.sec.gov/LATEST/search-index?q={q}&dateRange=custom&startdt={start}&enddt={end}"
               f"&forms=8-K,10-K,10-Q,S-1,424B4&from={frm}")
        j = sec_json(url)
        hits = j.get("hits", {}).get("hits", [])
        for h in hits:
            s = h["_source"]
            ciks = [int(c) for c in s.get("ciks", []) if str(c).isdigit()]
            if own_cik in ciks:
                continue
            rows.append({"file_date": s.get("file_date"), "form": s.get("form"), "ciks": ciks,
                         "names": "; ".join(s.get("display_names", []))})
        frm += len(hits)
        total = j.get("hits", {}).get("total", {}).get("value", 0)
        if not hits or frm >= min(total, 9_900):
            break
    df = pd.DataFrame(rows)
    if len(df):
        df["available"] = (pd.to_datetime(df["file_date"]) + pd.Timedelta(days=1)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    return df


# ---------------------------------------------------------------- news (live only)
def google_news(query: str) -> pd.DataFrame:
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    root = ET.fromstring(get(url))
    rows = []
    for it in root.iter("item"):
        pub = it.findtext("pubDate")
        when = email.utils.parsedate_to_datetime(pub) if pub else None
        rows.append({"title": it.findtext("title"), "source": it.findtext("source"),
                     "link": it.findtext("link"), "available": pd.Timestamp(when).tz_convert("UTC") if when else pd.NaT})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- world events
GDELT_QUERIES = {
    "oil": '(oil OR OPEC OR crude)',
    "conflict": '(war OR airstrike OR missile OR invasion)',
    "sanctions": '(sanctions OR tariff OR "export controls")',
    "fed": '("Federal Reserve" OR "interest rates" OR inflation)',
    "defense_budget": '("defense budget" OR Pentagon OR "defense spending")',
    "ai_chips": '("AI chips" OR "data center" OR semiconductor)',
}


def gdelt_timeline(query: str, start: str, end: str, mode: str = "timelinetone") -> pd.Series:
    """Daily average tone (or volume) of world news coverage matching a query (GDELT, 2017 onward)."""
    s = pd.Timestamp(start).strftime("%Y%m%d000000")
    e = pd.Timestamp(end).strftime("%Y%m%d235959")
    url = ("https://api.gdeltproject.org/api/v2/doc/doc?" + urllib.parse.urlencode(
        {"query": query + " sourcelang:english", "mode": mode, "format": "json",
         "startdatetime": s, "enddatetime": e, "timelinesmooth": 0}))
    j = json.loads(get(url, pause=8.0, tries=3))
    data = j.get("timeline", [{}])[0].get("data", [])
    ser = pd.Series({pd.Timestamp(d["date"][:8]): float(d["value"]) for d in data})
    return ser.sort_index()


def save(df, name: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    df.to_csv(path)
    return path
