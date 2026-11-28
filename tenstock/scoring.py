"""Frozen language-model scoring: each document becomes a fixed set of numbers.

The prompt, model and output fields below are part of the frozen design.
Requires ANTHROPIC_API_KEY (GitHub Actions secret).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

MODEL = "claude-haiku-5-5"
MAX_DOC_CHARS = 12_000
EVENT_TYPES = ["earnings", "guidance", "contract", "regulatory", "legal", "management",
               "deal", "product", "capital", "other"]
TEN = ["NVDA", "MU", "VRT", "LMT", "KTOS", "AVAV", "ISRG", "BSX", "XOM", "JPM"]

PROMPT = """You score one document about a public company for a research dataset.
Judge ONLY from the text below. Do not use anything you know about later events, later prices or how the story turned out.

Company of interest: {company} ({ticker})
Document type: {kind}
Document date: {date}

Return one JSON object and nothing else, with these keys:
"sentiment": number from -1 (clearly negative for the company's shareholders) to 1 (clearly positive)
"surprise": number from -1 to 1 for results or guidance versus expectations the text itself states; 0 if the text states none
"guidance_change": -1 (lowered), 0 (none or unchanged), 1 (raised)
"materiality": number from 0 (routine) to 1 (likely to move the stock)
"events": list drawn only from {events}
"mentions": object mapping any of these tickers named or clearly described in the text, other than {ticker}, to a tone from -1 to 1: {others}

Document:
<<<
{text}
>>>"""


def _cache_path(cache: Path, key: str) -> Path:
    return cache / f"{hashlib.sha1(key.encode()).hexdigest()}.json"


def score(text: str, ticker: str, company: str, kind: str, date: str, cache: Path) -> dict:
    """Score one document; results are cached so a document is scored once, ever."""
    cache.mkdir(parents=True, exist_ok=True)
    body = text[:MAX_DOC_CHARS]
    key = f"{MODEL}|{ticker}|{kind}|{date}|{body}"
    p = _cache_path(cache, key)
    if p.exists():
        return json.loads(p.read_text())
    prompt = PROMPT.format(company=company, ticker=ticker, kind=kind, date=date, text=body,
                           events=", ".join(EVENT_TYPES), others=", ".join(t for t in TEN if t != ticker))
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps({"model": MODEL, "max_tokens": 300, "temperature": 0,
                         "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                 "content-type": "application/json"})
    for k in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 529) and k < 4:
                time.sleep(10 * 2 ** k)
                continue
            raise
    raw = "".join(b.get("text", "") for b in out.get("content", []))
    res = parse(raw)
    p.write_text(json.dumps(res))
    return res


def parse(raw: str) -> dict:
    """Parse and clamp the model's JSON; anything malformed scores as neutral."""
    try:
        j = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception:
        j = {}
    clamp = lambda v, lo, hi: max(lo, min(hi, float(v))) if isinstance(v, (int, float)) else 0.0
    return {
        "sentiment": clamp(j.get("sentiment"), -1, 1),
        "surprise": clamp(j.get("surprise"), -1, 1),
        "guidance_change": int(clamp(j.get("guidance_change"), -1, 1)),
        "materiality": clamp(j.get("materiality"), 0, 1),
        "events": [e for e in (j.get("events") or []) if e in EVENT_TYPES],
        "mentions": {t: clamp(v, -1, 1) for t, v in (j.get("mentions") or {}).items() if t in TEN},
    }
