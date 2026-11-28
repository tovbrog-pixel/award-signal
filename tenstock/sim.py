"""Paper-trading simulator for the ten-stock experiment.

Daily order of events (design doc, Trading simulator):
  close of day t-1 recorded -> items collected overnight -> targets set at 8:30 ET
  from items stamped before 8:30 -> orders fill at the open of day t.

Rules implemented here:
  * Start: equal split of start cash at the first session's open; models adjust from session 2.
  * Fills at the official open plus a cost: half the typical spread plus price impact,
    floor 0.05% of trade value. Commissions $0.
  * T+1 settlement: sale proceeds become spendable at the next session's open.
  * A stock trades only when |target - current weight| > 2 percentage points.
  * Total traded value per session capped at 20% of portfolio value (pro rata).
  * Per-stock weight cap 25%; no shorting, no borrowing.
  * Dividends credited as cash on the ex-date (Yahoo publishes ex-dates only).
  * Idle cash (settled or not) accrues the 3-month T-bill rate, actual/360.
  * A stock whose price series ends is sold at its last close and the cash is held.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

TargetFn = Callable[[pd.Timestamp, "Portfolio"], dict]


@dataclass
class Rules:
    start_cash: float = 10_000.0
    weight_cap: float = 0.25
    threshold: float = 0.02
    daily_turnover_cap: float = 0.20
    cost_floor_bps: float = 5.0
    impact_coefficient_bps: float = 100.0
    # [upper bound of 20-day average dollar volume, half-spread bps]
    half_spread_table: list = field(default_factory=lambda: [
        [5e6, 25.0], [2e7, 12.0], [1e8, 6.0], [1e9, 3.0], [float("inf"), 1.5]])

    def cost_frac(self, trade_value: float, adv: float) -> float:
        adv = adv if adv and adv > 0 and np.isfinite(adv) else 1e6
        hs = next(b for u, b in self.half_spread_table if adv < u)
        impact = self.impact_coefficient_bps * np.sqrt(abs(trade_value) / adv)
        return max(self.cost_floor_bps, hs + impact) / 10_000


@dataclass
class Portfolio:
    shares: dict
    settled: float
    unsettled: float = 0.0
    costs_paid: float = 0.0
    traded_value: float = 0.0

    def cash(self) -> float:
        return self.settled + self.unsettled

    def value(self, px: dict) -> float:
        return self.cash() + sum(n * px[t] for t, n in self.shares.items() if n and t in px)

    def weights(self, px: dict) -> dict:
        v = self.value(px)
        return {t: (n * px[t] / v if v > 0 and t in px else 0.0) for t, n in self.shares.items()}


class Market:
    """Aligned daily opens, closes, dividends and 20-day ADV for a set of tickers."""

    def __init__(self, prices: dict, sessions: pd.DatetimeIndex, tbill: pd.Series | None = None):
        self.sessions = pd.DatetimeIndex(sessions)
        self.tickers = sorted(prices)
        cols = {}
        for k in ("open", "close", "volume", "dividend"):
            cols[k] = pd.DataFrame({t: prices[t][k] if k in prices[t] else 0.0 for t in self.tickers}).reindex(self.sessions)
        self.open, self.close = cols["open"], cols["close"]
        self.dividend = cols["dividend"].fillna(0.0)
        dv = (self.close * cols["volume"])
        self.adv = dv.rolling(20, min_periods=5).mean().shift(1)
        last = {t: prices[t]["close"].dropna().index.max() for t in self.tickers}
        self.last_date = last
        rate = (tbill.reindex(self.sessions).ffill().bfill() / 100.0) if tbill is not None else pd.Series(0.0, index=self.sessions)
        self.tbill = rate.fillna(0.0)


def _apply_orders(p: Portfolio, targets: dict, opens: dict, adv: dict, rules: Rules, initial: bool) -> None:
    value = p.value(opens)
    if value <= 0:
        return
    cur = p.weights(opens)
    tgt = {t: min(max(float(w), 0.0), rules.weight_cap) for t, w in targets.items() if t in opens}
    s = sum(tgt.values())
    if s > 1.0:
        tgt = {t: w / s for t, w in tgt.items()}
    deltas = {}
    for t in set(cur) | set(tgt):
        if t not in opens:
            continue
        d = tgt.get(t, 0.0) - cur.get(t, 0.0)
        if initial or abs(d) > rules.threshold:
            deltas[t] = d * value
    gross = sum(abs(x) for x in deltas.values())
    cap = rules.daily_turnover_cap * value
    if not initial and gross > cap > 0:
        deltas = {t: x * cap / gross for t, x in deltas.items()}
    # sells first: proceeds settle next session
    for t, x in deltas.items():
        if x < 0:
            sell_val = min(-x, p.shares.get(t, 0.0) * opens[t])
            if sell_val <= 0:
                continue
            c = rules.cost_frac(sell_val, adv.get(t, np.nan)) * sell_val
            p.shares[t] = p.shares.get(t, 0.0) - sell_val / opens[t]
            if p.shares[t] < 1e-12:
                p.shares[t] = 0.0
            p.unsettled += sell_val - c
            p.costs_paid += c
            p.traded_value += sell_val
    buys = {t: x for t, x in deltas.items() if x > 0}
    need = sum(x * (1 + rules.cost_frac(x, adv.get(t, np.nan))) for t, x in buys.items())
    scale = min(1.0, p.settled / need) if need > 0 else 0.0
    for t, x in buys.items():
        x *= scale
        if x <= 0:
            continue
        c = rules.cost_frac(x, adv.get(t, np.nan)) * x
        p.shares[t] = p.shares.get(t, 0.0) + x / opens[t]
        p.settled -= x + c
        p.costs_paid += c
        p.traded_value += x
    p.settled = max(p.settled, 0.0)


def run(market: Market, tickers: list, target_fn: TargetFn | None, rules: Rules = Rules(),
        start: str | None = None, end: str | None = None, initial: dict | None = None) -> pd.DataFrame:
    """Simulate one arm. target_fn(date, portfolio) returns target weights for that session's open.

    target_fn=None holds the initial allocation (buy and hold).
    Returns one row per session: value at the close, cash, costs to date, turnover to date, weights.
    """
    sess = market.sessions
    if start:
        sess = sess[sess >= pd.Timestamp(start)]
    if end:
        sess = sess[sess <= pd.Timestamp(end)]
    p = Portfolio(shares={t: 0.0 for t in tickers}, settled=rules.start_cash)
    init = initial or {t: 1.0 / len(tickers) for t in tickers}
    rows = []
    prev = None
    for i, d in enumerate(sess):
        # interest on cash since the previous session (actual/360)
        if prev is not None:
            days = (d - prev).days
            r = float(market.tbill.loc[prev]) * days / 360.0
            p.settled *= 1 + r
            p.unsettled *= 1 + r
        # T+1: yesterday's sale proceeds settle before today's open
        p.settled += p.unsettled
        p.unsettled = 0.0
        opens = {t: float(market.open.at[d, t]) for t in tickers
                 if pd.notna(market.open.at[d, t]) and market.open.at[d, t] > 0}
        closes = {t: float(market.close.at[d, t]) for t in tickers if pd.notna(market.close.at[d, t])}
        adv = {t: float(market.adv.at[d, t]) for t in tickers}
        if i == 0:
            _apply_orders(p, init, opens, adv, rules, initial=True)
        elif target_fn is not None:
            tgt = target_fn(d, p)
            if tgt is not None:
                _apply_orders(p, tgt, opens, adv, rules, initial=False)
        # dividends on the ex-date
        for t in tickers:
            dv = float(market.dividend.at[d, t])
            if dv and p.shares.get(t):
                p.unsettled += dv * p.shares[t]
        # delisting: sell at the last close
        for t in tickers:
            if p.shares.get(t) and market.last_date.get(t) is not None and d == market.last_date[t] and d != sess[-1]:
                val = p.shares[t] * closes[t]
                c = rules.cost_frac(val, adv.get(t, np.nan)) * val
                p.unsettled += val - c
                p.costs_paid += c
                p.traded_value += val
                p.shares[t] = 0.0
        mark = {t: closes.get(t, opens.get(t, 0.0)) for t in tickers}
        v = p.value(mark)
        row = {"date": d, "value": v, "cash": p.cash(), "costs": p.costs_paid, "traded": p.traded_value}
        row.update({f"w_{t}": w for t, w in p.weights(mark).items()})
        rows.append(row)
        prev = d
    return pd.DataFrame(rows).set_index("date")


def turnover(res: pd.DataFrame, start_cash: float) -> float:
    """Average daily traded value as a share of portfolio value, excluding the initial buy."""
    if len(res) < 2:
        return 0.0
    traded = res["traded"].diff().iloc[1:]
    return float((traded / res["value"].shift(1).iloc[1:]).mean())
