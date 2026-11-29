"""Arm A (about 20,000 weights) and arm B (about 1,000,000 weights): plain multilayer
networks in NumPy, frozen in design. Each reads the last 20 sessions of features for one
stock (stock plus market features) and predicts that stock's return over the next 20
sessions, open to open, minus the T-bill return. Weights = softmax over the ten
predictions and cash (score 0) at temperature TAU; the simulator applies the 25% cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES

LOOKBACK = 20
HORIZON = 20
TAU = 0.02
ARCH = {"A": [24], "B": [768, 384]}
SEED = 0


@dataclass
class MLP:
    W: list
    b: list
    mu: np.ndarray
    sd: np.ndarray
    y_scale: float = 1.0

    @classmethod
    def init(cls, n_in: int, hidden: list, seed: int = SEED):
        rng = np.random.default_rng(seed)
        sizes = [n_in] + hidden + [1]
        W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        W[-1] *= 0.01  # start near zero predictions
        b = [np.zeros(s, np.float32) for s in sizes[1:]]
        return cls(W, b, np.zeros(n_in, np.float32), np.ones(n_in, np.float32))

    def n_weights(self) -> int:
        return int(sum(w.size for w in self.W) + sum(x.size for x in self.b))

    def _norm(self, X):
        return np.clip((X - self.mu) / self.sd, -5, 5).astype(np.float32)

    def forward(self, X, keep=False):
        h = self._norm(X)
        acts = [h]
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        return (h[:, 0], acts) if keep else h[:, 0] * self.y_scale

    def save(self, path: Path):
        np.savez_compressed(path, mu=self.mu, sd=self.sd, n=len(self.W), y_scale=self.y_scale,
                            **{f"W{i}": w for i, w in enumerate(self.W)}, **{f"b{i}": x for i, x in enumerate(self.b)})

    @classmethod
    def load(cls, path: Path):
        z = np.load(path)
        n = int(z["n"])
        return cls([z[f"W{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)], z["mu"], z["sd"], float(z["y_scale"]))


def windows(feat: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[np.ndarray, list]:
    """Stack the last LOOKBACK sessions of features per (date, ticker) into one row."""
    tickers = sorted(feat.index.get_level_values("ticker").unique())
    all_dates = feat.index.get_level_values("date").unique().sort_values()
    cube = np.stack([feat.xs(t, level="ticker").reindex(all_dates)[FEATURES].to_numpy(np.float32)
                     for t in tickers], axis=1)  # (T, N, F)
    pos = {d: i for i, d in enumerate(all_dates)}
    rows, keys = [], []
    for d in dates:
        i = pos.get(d)
        if i is None or i < LOOKBACK - 1:
            continue
        block = cube[i - LOOKBACK + 1: i + 1]  # (L, N, F)
        for j, t in enumerate(tickers):
            rows.append(block[:, j, :].reshape(-1))
            keys.append((d, t))
    return (np.stack(rows) if rows else np.zeros((0, LOOKBACK * len(FEATURES)), np.float32)), keys


def labels(opens: pd.DataFrame, tbill: pd.Series, keys: list) -> np.ndarray:
    """Open-to-open return over HORIZON sessions minus the T-bill return over the same days."""
    idx = {d: i for i, d in enumerate(opens.index)}
    y = np.full(len(keys), np.nan, np.float32)
    for k, (d, t) in enumerate(keys):
        i = idx.get(d)
        if i is None or i + HORIZON >= len(opens.index):
            continue
        o0, o1 = opens[t].iloc[i], opens[t].iloc[i + HORIZON]
        days = (opens.index[i + HORIZON] - d).days
        cash = float(tbill.get(d, 0.0)) / 100.0 * days / 360.0
        if o0 and o1 and np.isfinite(o0) and np.isfinite(o1):
            y[k] = o1 / o0 - 1 - cash
    return y


def train(X: np.ndarray, y: np.ndarray, arm: str, epochs: int = 30, lr: float = 1e-3, batch: int = 256,
          wd: float = 1e-4, val_frac: float = 0.15, patience: int = 3, seed: int = SEED) -> tuple[MLP, dict]:
    """Adam on mean squared error, chronological validation split, early stopping."""
    ok = np.isfinite(y)
    X, y = X[ok], np.clip(y[ok], -0.5, 0.5)
    n_val = int(len(y) * val_frac)
    Xt, yt, Xv, yv = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
    m = MLP.init(X.shape[1], ARCH[arm], seed)
    m.mu = Xt.mean(0)
    m.sd = Xt.std(0) + 1e-6
    ys = float(yt.std()) or 1.0
    yt, yv = yt / ys, yv / ys  # train on standardized labels; predictions rescaled by y_scale
    rng = np.random.default_rng(seed)
    params = m.W + m.b
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    step, best, best_state, bad = 0, np.inf, None, 0
    hist = []
    for ep in range(epochs):
        order = rng.permutation(len(yt))
        for s in range(0, len(order), batch):
            idx = order[s: s + batch]
            pred, acts = m.forward(Xt[idx], keep=True)
            g = (2.0 / len(idx)) * (pred - yt[idx])[:, None]
            grads_W, grads_b = [None] * len(m.W), [None] * len(m.b)
            for i in range(len(m.W) - 1, -1, -1):
                grads_W[i] = acts[i].T @ g + wd * m.W[i]
                grads_b[i] = g.sum(0)
                if i:
                    g = (g @ m.W[i].T) * (acts[i] > 0)
            step += 1
            for p, gr, mo, ve in zip(params, grads_W + grads_b, mom, vel):
                mo *= 0.9; mo += 0.1 * gr
                ve *= 0.999; ve += 0.001 * gr * gr
                p -= lr * (mo / (1 - 0.9 ** step)) / (np.sqrt(ve / (1 - 0.999 ** step)) + 1e-8)
        vloss = float(np.mean((m.forward(Xv, keep=True)[0] - yv) ** 2)) if n_val else 0.0
        hist.append(vloss)
        if vloss < best - 1e-7:
            best, bad = vloss, 0
            best_state = ([w.copy() for w in m.W], [x.copy() for x in m.b])
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        m.W, m.b = best_state
    m.y_scale = ys
    zero = float(np.mean(yv ** 2)) if n_val else 0.0  # error of always predicting zero excess return
    return m, {"val_mse": best, "val_mse_zero": zero, "skill": (1 - best / zero) if zero else 0.0,
               "epochs": len(hist), "n_train": int(len(yt)), "n_weights": m.n_weights()}


def target_weights(m: MLP, X_today: np.ndarray, tickers: list) -> dict:
    """Softmax over predicted excess returns and cash (score 0)."""
    s = m.forward(X_today).astype(np.float64)
    z = np.append(s, 0.0) / TAU
    z -= z.max()
    w = np.exp(z) / np.exp(z).sum()
    return dict(zip(tickers, w[:-1].round(6)))
