"""Benchmarks and the random-portfolio comparison (design doc, Scorecard)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import sim


def equal_weight_fn(tickers: list):
    """10% each, rebalanced on the first session of each calendar quarter."""
    state = {"q": None}

    def fn(d: pd.Timestamp, p):
        q = (d.year, (d.month - 1) // 3)
        if state["q"] is None:
            state["q"] = q
            return None
        if q != state["q"]:
            state["q"] = q
            return {t: 1.0 / len(tickers) for t in tickers}
        return None
    return fn


def draw_tickers(pools: dict, mix: dict, rng: np.random.Generator) -> list:
    out = []
    for g, n in mix.items():
        out += list(rng.choice(sorted(pools[g]), size=n, replace=False))
    return out


def random_trader_fn(tickers: list, p_change: float, rng: np.random.Generator, weight_cap: float = 0.25):
    """Each session, with probability p_change, picks new random target weights
    (stocks plus cash, Dirichlet(1)), capped at weight_cap per stock like the models."""

    def fn(d, p):
        if rng.random() >= p_change:
            return None
        w = rng.dirichlet(np.ones(len(tickers) + 1))
        w = np.minimum(w[:-1], weight_cap)
        return dict(zip(tickers, w))
    return fn


def calibrate_p(market: sim.Market, tickers: list, target_turnover: float, rules: sim.Rules,
                start=None, end=None, seed: int = 0, iters: int = 8) -> float:
    """Find the change probability whose average daily turnover matches the model's."""
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        rng = np.random.default_rng(seed)
        res = sim.run(market, tickers, random_trader_fn(tickers, mid, rng, rules.weight_cap), rules, start, end)
        if sim.turnover(res, rules.start_cash) < target_turnover:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def random_portfolios(market: sim.Market, pools: dict, mix: dict, p_change: float, rules: sim.Rules,
                      n: int = 1000, start=None, end=None, seed: int = 1) -> pd.DataFrame:
    """Value path of n random portfolios; columns = draw number."""
    rng = np.random.default_rng(seed)
    paths = {}
    for k in range(n):
        tick = draw_tickers(pools, mix, rng)
        res = sim.run(market, tick, random_trader_fn(tick, p_change, rng, rules.weight_cap), rules, start, end)
        paths[k] = res["value"]
    return pd.DataFrame(paths)


def share_beaten(model_value: float, random_values: pd.Series) -> float:
    return float((random_values < model_value).mean())


def checkpoint(arms: dict, randoms: pd.DataFrame | None, date, start_cash: float = 10_000.0) -> pd.DataFrame:
    """One scorecard row per arm at a checkpoint date (value, return on start cash, largest drop)."""
    d = pd.Timestamp(date)
    spy = arms.get("sp500")
    rows = []
    for name, res in arms.items():
        r = res.loc[:d]
        v = float(r["value"].iloc[-1])
        ret = v / start_cash - 1
        dd = float((r["value"] / r["value"].cummax() - 1).min())
        row = {"arm": name, "value": round(v, 2), "return": ret, "largest_drop": dd,
               "costs": float(r["costs"].iloc[-1])}
        if spy is not None:
            row["above_sp500"] = ret - (float(spy.loc[:d, "value"].iloc[-1]) / start_cash - 1)
        if randoms is not None and name.startswith("model"):
            row["random_beaten"] = share_beaten(v, randoms.loc[:d].iloc[-1])
        rows.append(row)
    return pd.DataFrame(rows).set_index("arm")
