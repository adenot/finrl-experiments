"""E.28 — stationary block-bootstrap regime augmentation for training.

The E.16–E.26 sprint plus the bootstrap noise-band diagnostic (ROADMAP "EVAL
diagnostic") established that the binding constraint is *data scarcity*: with only
5–7 walk-forward windows the policy fits a single temporal ordering of the real
series, and the honest crowd vote splits into a few great seeds and many
catastrophic ones (E.25: 2/10 vs 8/10). B.4 added more *real* history and failed —
but B.4 still trained on ONE fixed ordering. This module attacks the ordering
overfit directly: it manufactures many statistically-faithful *reorderings* of the
real training window via the Politis–Romano **stationary block bootstrap** (random
geometric block lengths, circular wrap), so each training episode sees a different
plausible regime sequence built only from real blocks.

Key properties (why this is not B.4 and not E.18):
- It invents **no** new dynamics — every block is a contiguous slice of real
  BTC/ETH/SOL history, so vol clustering and within-block trend are preserved.
- It only reshuffles **which regime follows which**, turning the per-window
  outcome from 1 realization into K. The thesis: if the catastrophic seeds
  overfit the single ordering, training across K orderings compresses that
  variance and lifts the fragile 2023–26 chain.
- Eval/backtest are **never** augmented (real OOS only); ``tech_scale`` stays fit
  on the real train split. So this is a pure training-data-diversity change.

Construction (per path): block-bootstrap the JOINT per-date daily log-return +
intrabar candle shape across all tickers (shared resample index ⇒ cross-asset
correlation preserved), rebuild a synthetic OHLCV path from a real start price,
then recompute the project's standard 12 indicators with the same stockstats +
Phase-B + cross-asset pipeline as ``data/build_dataset.py``. Output is a list of
``(price_array, tech_array)`` the same shape as the real train arrays.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from stockstats import wrap

from shared.data_utils import (
    INDICATORS, STOCKSTATS_INDICATORS, df_to_arrays, get_indicators,
)


def _stationary_block_index(T: int, block_mean: int, rng: np.random.Generator) -> np.ndarray:
    """Politis–Romano stationary bootstrap index of length T (circular wrap).

    Block lengths are geometric with mean ``block_mean`` (p = 1/block_mean), so
    the resampling is stationary (no fixed block grid). Returns an int array of
    positions into [0, T)."""
    p = 1.0 / max(1, block_mean)
    idx = np.empty(T, dtype=np.int64)
    cur = int(rng.integers(T))
    for t in range(T):
        idx[t] = cur
        if rng.random() < p:
            cur = int(rng.integers(T))       # start a new block at a random point
        else:
            cur = (cur + 1) % T              # continue the current block (wrap)
    return idx


def _recompute_indicators(long_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute the 12 base INDICATORS on a synthetic long-form OHLCV frame.

    Mirrors ``data/build_dataset.py``: per-ticker stockstats indicators, per-asset
    Phase-B drawdown/regime features, and the cross-asset eth_btc_* features
    broadcast onto every ticker row. Warm-up NaNs are b/ffilled per ticker exactly
    as the builder does, so the feature distribution matches the real CSV."""
    frames = []
    for tic, g in long_df.groupby("tic"):
        g = g.sort_values("date").reset_index(drop=True)
        sdf = wrap(g.copy())
        for ind in STOCKSTATS_INDICATORS:
            _ = sdf[ind]
        d = pd.DataFrame(sdf)
        if d.index.name == "date":
            d = d.reset_index()
        close = d["close"].astype(float)
        roll_max_90 = close.rolling(window=90, min_periods=1).max()
        d["dd_from_90_ath"] = (close / roll_max_90) - 1.0
        sma_50 = close.rolling(window=50, min_periods=1).mean()
        d["regime_50sma"] = np.sign(close - sma_50).astype(float)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    wide = df.pivot(index="date", columns="tic", values="close").sort_index()
    eth_btc_log = np.log(wide["ETH"].astype(float) / wide["BTC"].astype(float))
    eth_btc_mom_30 = eth_btc_log - eth_btc_log.shift(30)
    cross = pd.DataFrame({
        "date": wide.index,
        "eth_btc_log": eth_btc_log.values,
        "eth_btc_mom_30": eth_btc_mom_30.values,
    })
    df = df.merge(cross, on="date", how="left")

    ind_cols = [c for c in df.columns if c in INDICATORS]
    for c in ind_cols:
        df[c] = df.groupby("tic")[c].transform(lambda s: s.bfill().ffill())
    return df.sort_values(["date", "tic"]).reset_index(drop=True)


def make_paths(train_df: pd.DataFrame, n_paths: int, block_mean: int,
               seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate ``n_paths`` bootstrapped (price_array, tech_array) pairs.

    Each pair is the same shape as ``df_to_arrays(train_df)`` and uses the same
    indicator order (get_indicators on the rebuilt frame == the base INDICATORS)."""
    tickers = sorted(train_df["tic"].unique())
    dates = sorted(train_df["date"].unique())
    T = len(dates)

    # Per-ticker real series aligned to the date axis: start price, daily
    # log-returns, and same-bar intrabar candle ratios (open/high/low ÷ close).
    by: dict[str, dict] = {}
    for tic in tickers:
        g = (train_df[train_df["tic"] == tic]
             .set_index("date").reindex(dates))
        c = g["close"].astype(float).to_numpy()
        o = g["open"].astype(float).to_numpy()
        h = g["high"].astype(float).to_numpy()
        lo = g["low"].astype(float).to_numpy()
        v = g["volume"].astype(float).to_numpy()
        lr = np.zeros(T)
        lr[1:] = np.log(c[1:] / c[:-1])
        with np.errstate(divide="ignore", invalid="ignore"):
            by[tic] = dict(c0=float(c[0]), lr=lr,
                           ro=np.where(c > 0, o / c, 1.0),
                           rh=np.where(c > 0, h / c, 1.0),
                           rl=np.where(c > 0, lo / c, 1.0),
                           v=v)

    rng = np.random.default_rng(seed)
    paths: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_paths):
        idx = _stationary_block_index(T, block_mean, rng)  # shared across tickers
        rows = []
        for tic in tickers:
            b = by[tic]
            lr_boot = b["lr"][idx].copy()
            lr_boot[0] = 0.0  # first synthetic bar = real start price, no jump
            close = b["c0"] * np.exp(np.cumsum(lr_boot))
            rows.append(pd.DataFrame({
                "date": dates, "tic": tic,
                "open": close * b["ro"][idx],
                "high": close * b["rh"][idx],
                "low": close * b["rl"][idx],
                "close": close,
                "volume": b["v"][idx],
            }))
        syn = pd.concat(rows, ignore_index=True)
        syn = _recompute_indicators(syn)
        price, tech = df_to_arrays(syn, get_indicators(syn))
        paths.append((price.astype(np.float64), tech.astype(np.float64)))
    return paths


def load_or_make_paths(train_df: pd.DataFrame, n_paths: int, block_mean: int,
                       seed: int, cache: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Window-level cache so all model seeds reuse one bootstrap bank.

    The bank is deterministic in ``seed`` (set per window, not per model seed), so
    every model seed trains on the SAME K reorderings — a clean one-variable
    comparison — while each model seed visits them in its own order via the env's
    RNG."""
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache)
        prices, techs = z["prices"], z["techs"]
        return [(prices[i], techs[i]) for i in range(prices.shape[0])]
    paths = make_paths(train_df, n_paths, block_mean, seed)
    prices = np.stack([p for p, _ in paths])
    techs = np.stack([t for _, t in paths])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, prices=prices, techs=techs)
    return paths
