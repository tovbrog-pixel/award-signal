"""Load and assemble stored data for training and the daily run."""

from __future__ import annotations

import json
from pathlib import Path

import exchange_calendars as xc
import pandas as pd
import yaml

from tenstock import collect, scoring
from tenstock.scoring import TEN

D = collect.DATA
U = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "universe.yaml"))
NAMES = {s["ticker"]: s["company"] for s in U["stocks"]}
MODELS = Path(__file__).resolve().parents[1] / "models"


def sessions(start="2015-01-01", end=None) -> pd.DatetimeIndex:
    end = end or (pd.Timestamp.today() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    s = xc.get_calendar("XNYS").sessions_in_range(start, end)
    return s.tz_localize(None) if s.tz is not None else s


def load_prices(tickers) -> dict:
    out = {}
    for t in tickers:
        p = D / "prices" / f"{t}.csv"
        if p.exists():
            out[t] = pd.read_csv(p, index_col=0, parse_dates=True)
    return out


def load_fred() -> pd.DataFrame:
    return pd.read_csv(D / "fred.csv", index_col=0, parse_dates=True)


def load_gdelt() -> pd.DataFrame:
    """History file plus the daily run's live file (live values win on overlapping days)."""
    parts = [pd.read_csv(D / f, index_col=0, parse_dates=True) for f in ("gdelt.csv", "gdelt_live.csv") if (D / f).exists()]
    if not parts:
        return pd.DataFrame()
    g = pd.concat(parts)
    return g[~g.index.duplicated(keep="last")].sort_index()


def load_xrefs() -> dict:
    out = {}
    for t in TEN:
        p = D / "xrefs" / f"{t}.csv"
        if p.exists() and p.stat().st_size > 5:
            df = pd.read_csv(p)
            if len(df):
                df["available"] = pd.to_datetime(df["available"], utc=True)
                out[t] = df
    return out


def filings_index() -> pd.DataFrame:
    df = pd.read_csv(D / "filings_index.csv")
    df["available"] = pd.to_datetime(df["available"], utc=True)
    return df


def scored_docs(score_missing: bool) -> pd.DataFrame:
    """Every filing text and news item with its scores. Unscored items are scored when
    score_missing is True (needs ANTHROPIC_API_KEY); otherwise they are left out."""
    cache = D / "scores"
    rows = []
    idx = filings_index()
    for _, r in idx[idx["form"].isin(["8-K", "10-Q", "10-K"])].iterrows():
        p = D / "texts" / f"{r['accessionNumber']}.txt"
        if not p.exists():
            continue
        rows.append({"ticker": r["ticker"], "available": r["available"], "kind": r["form"],
                     "date": str(r["filingDate"]), "text": p.read_text()})
    news_p = D / "news.csv"
    if news_p.exists():
        nw = pd.read_csv(news_p)
        nw["available"] = pd.to_datetime(nw["available"], utc=True)
        # one document per company per 8:30 window: the batch of headlines
        nw["window"] = nw["available"].dt.tz_convert("America/New_York").dt.floor("D")
        for (t, w), g in nw.groupby(["ticker", "window"]):
            text = "\n".join(f"- {h} ({s})" for h, s in zip(g["title"], g["source"].fillna("")))
            rows.append({"ticker": t, "available": g["available"].max(), "kind": "news",
                         "date": str(w.date()), "text": text})
    out = []
    for r in rows:
        kind = "news" if r["kind"] == "news" else "filing"
        label = "batch of news headlines" if kind == "news" else f"SEC {r['kind']} filing"
        key_path = scoring._cache_path(cache, f"{scoring.MODEL}|{r['ticker']}|{label}|{r['date']}|{r['text'][:scoring.MAX_DOC_CHARS]}")
        if key_path.exists():
            s = json.loads(key_path.read_text())
        elif score_missing:
            s = scoring.score(r["text"], r["ticker"], NAMES[r["ticker"]], label, r["date"], cache)
        else:
            continue
        out.append({"ticker": r["ticker"], "available": r["available"], "kind": kind, **s})
    df = pd.DataFrame(out)
    if not len(df):
        df = pd.DataFrame(columns=["ticker", "available", "kind", "sentiment", "surprise", "guidance_change",
                                   "materiality", "events", "mentions"])
    return df


def form4() -> pd.DataFrame:
    idx = filings_index()
    return idx[idx["form"] == "4"][["ticker", "available"]]
