"""Fetch separate BTC-USD and ETH-USD daily OHLCV and produce
``crypto_btc_eth_processed.csv`` with the project's standard indicator set.

Replaces the single-asset BTC/ETH-ratio dataset that the project shipped
with originally. Two-asset data lets both the RL envs (which already
handle ``num_assets > 1``) and the momentum baseline emit *3-state*
signals: long BTC, long ETH, cash.

Run from project root::

    python -m data.build_dataset --start 2021-01-01 --end 2026-05-15

Writes ``data/crypto_btc_eth_processed.csv`` (long format, columns:
``date, tic, open, high, low, close, volume, <indicators...>``).
The previous single-asset file is preserved separately as
``data/crypto_btc_eth_ratio_processed.csv`` for audit.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from stockstats import wrap

from shared.data_utils import INDICATORS, STOCKSTATS_INDICATORS, EXT_INDICATORS


DATA_DIR = Path("data")
TICKERS = [("BTC-USD", "BTC"), ("ETH-USD", "ETH"), ("SOL-USD", "SOL")]


def _parse_tickers(spec: str) -> list[tuple[str, str]]:
    """Parse a ``--tickers`` spec like 'BTC-USD:BTC,ETH-USD:ETH' into pairs.

    Each comma-separated entry is ``<yf_symbol>:<project_tic>``. Used to build a
    wider universe (e.g. + BNB) without mutating the default TICKERS — the
    column sort order in df_to_arrays then determines per-asset indices, which
    is why the env derives btc_index from the data rather than assuming 0.
    """
    pairs = []
    for entry in spec.split(","):
        entry = entry.strip()
        if not entry:
            continue
        yf_sym, _, tic = entry.partition(":")
        if not tic:
            raise SystemExit(f"--tickers entry '{entry}' must be '<yf_symbol>:<tic>'")
        pairs.append((yf_sym.strip(), tic.strip()))
    return pairs


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2021-01-01",
                   help="First daily bar to fetch (inclusive). Default matches the original dataset.")
    p.add_argument("--end", default=None,
                   help="Last daily bar to fetch (exclusive). Default = today.")
    p.add_argument("--out", default=str(DATA_DIR / "crypto_btc_eth_processed.csv"),
                   help="Output CSV path.")
    p.add_argument("--tickers", default=None,
                   help="Override the default universe. Comma-separated "
                        "'<yf_symbol>:<tic>' pairs, e.g. "
                        "'BTC-USD:BTC,ETH-USD:ETH,SOL-USD:SOL,BNB-USD:BNB'. "
                        "Default uses the module TICKERS list.")
    p.add_argument("--no-backup", action="store_true",
                   help="Do not back up an existing output CSV before overwriting.")
    p.add_argument("--ext-features", action="store_true",
                   help="E.18 — also compute the extended feature set "
                        "(vol_30, ret_14, sol_btc_log, sol_btc_mom_30). Write to a "
                        "separate *_ext_processed.csv path so base datasets are "
                        "untouched. Requires SOL in the universe for the cross-asset "
                        "SOL/BTC features.")
    return p.parse_args()


def _fetch_one(yf_symbol: str, project_tic: str, start: str, end: str | None) -> pd.DataFrame:
    """Download daily OHLCV for one ticker; return long-form rows for the project."""
    raw = yf.download(yf_symbol, start=start, end=end, progress=False, auto_adjust=False)
    if raw is None or raw.empty:
        raise SystemExit(f"yfinance returned no data for {yf_symbol}")
    # yf returns a MultiIndex on columns when multiple tickers; for a single
    # symbol it's flat. Normalize.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    raw = raw.reset_index()
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"]).dt.strftime("%Y-%m-%d"),
        "tic": project_tic,
        "open": raw["Open"].astype(float),
        "high": raw["High"].astype(float),
        "low": raw["Low"].astype(float),
        "close": raw["Close"].astype(float),
        "volume": raw["Volume"].astype(float),
    })
    return out


def _add_indicators(per_tic: pd.DataFrame) -> pd.DataFrame:
    """Compute the project's INDICATORS list per ticker using stockstats.

    stockstats.wrap promotes ``date`` to the frame index — restore it as a
    column so the downstream long-form layout is preserved.
    """
    sdf = wrap(per_tic.copy())
    for ind in STOCKSTATS_INDICATORS:
        _ = sdf[ind]  # triggers stockstats to compute and cache the column
    df = pd.DataFrame(sdf)
    if df.index.name == "date":
        df = df.reset_index()
    return df


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not args.no_backup:
        # Pick a backup name that doesn't collide with an existing audit copy.
        # The original 1-asset ratio file already lives at *ratio_processed.csv;
        # subsequent rebuilds get *8ind_processed.csv etc.
        candidates = [
            "crypto_btc_eth_ratio_processed.csv",
            "crypto_btc_eth_8ind_processed.csv",
        ]
        backup = None
        for name in candidates:
            candidate = out_path.with_name(name)
            if not candidate.exists():
                backup = candidate
                break
        if backup is None:
            backup = out_path.with_name(
                f"crypto_btc_eth_backup_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv"
            )
        shutil.copy2(out_path, backup)
        print(f"  backed up existing dataset → {backup}")

    tickers = _parse_tickers(args.tickers) if args.tickers else TICKERS

    frames = []
    for yf_sym, tic in tickers:
        print(f"[fetch] {yf_sym} ({tic})  {args.start} → {args.end or 'today'}")
        per_tic = _fetch_one(yf_sym, tic, args.start, args.end)
        per_tic = _add_indicators(per_tic)
        # Per-asset Phase B features: drawdown from 90d ATH, 50d SMA regime sign.
        close = per_tic["close"].astype(float)
        roll_max_90 = close.rolling(window=90, min_periods=1).max()
        per_tic["dd_from_90_ath"] = (close / roll_max_90) - 1.0  # 0 at ATH, negative below
        sma_50 = close.rolling(window=50, min_periods=1).mean()
        per_tic["regime_50sma"] = np.sign(close - sma_50).astype(float)
        if args.ext_features:
            # E.18 per-asset features. log-returns drive realized vol + momentum.
            log_ret = np.log(close / close.shift(1))
            per_tic["vol_30"] = log_ret.rolling(window=30, min_periods=5).std()
            per_tic["ret_14"] = np.log(close / close.shift(14))
        frames.append(per_tic)
        print(f"  {len(per_tic)} bars, dates {per_tic['date'].iloc[0]} → {per_tic['date'].iloc[-1]}")

    df = pd.concat(frames, ignore_index=True)

    # Cross-asset Phase B features: log(ETH/BTC) and its 30d momentum. Same value
    # is copied onto both the BTC and ETH rows for a given date so it slots into
    # the standard per-asset tech_array layout without any env shape change.
    wide = df.pivot(index="date", columns="tic", values="close").sort_index()
    eth_btc_log = np.log(wide["ETH"].astype(float) / wide["BTC"].astype(float))
    eth_btc_mom_30 = eth_btc_log - eth_btc_log.shift(30)
    cross = pd.DataFrame({
        "date": wide.index,
        "eth_btc_log": eth_btc_log.values,
        "eth_btc_mom_30": eth_btc_mom_30.values,
    })
    df = df.merge(cross, on="date", how="left")

    if args.ext_features:
        # E.18 cross-asset SOL/BTC features — the SOL analogue of eth_btc_*,
        # broadcast onto every ticker row for a date like the ETH ones.
        if "SOL" not in wide.columns:
            raise SystemExit("--ext-features needs SOL in the universe for sol_btc_* features")
        sol_btc_log = np.log(wide["SOL"].astype(float) / wide["BTC"].astype(float))
        sol_btc_mom_30 = sol_btc_log - sol_btc_log.shift(30)
        cross_sol = pd.DataFrame({
            "date": wide.index,
            "sol_btc_log": sol_btc_log.values,
            "sol_btc_mom_30": sol_btc_mom_30.values,
        })
        df = df.merge(cross_sol, on="date", how="left")

    # Drop initial rows where indicators haven't warmed up enough — match the
    # original processed CSV's behavior of starting from a clean indicator state.
    df = df.sort_values(["tic", "date"]).reset_index(drop=True)
    n_per_tic = df.groupby("tic").size().to_dict()
    print(f"\n  rows per ticker: {n_per_tic}")
    print(f"  total rows: {len(df)}, columns: {list(df.columns)}")

    # Indicators introduce NaNs for the first ~60 bars (longest indicator is
    # close_60_sma). Forward-fill from the per-ticker mean for those NaNs so
    # downstream code doesn't need null handling; the env's first lookback bar
    # is well past the warmup so this only affects pre-2021-03 data anyway.
    ind_cols = [c for c in df.columns if c in EXT_INDICATORS]
    for c in ind_cols:
        df[c] = df.groupby("tic")[c].transform(lambda s: s.bfill().ffill())

    # Drop any row that's still NaN after fill (shouldn't happen but defensive).
    before = len(df)
    df = df.dropna(subset=["close"] + ind_cols).reset_index(drop=True)
    if len(df) != before:
        print(f"  dropped {before - len(df)} NaN rows")

    # Align dates across tickers (both must have every date) — drop dates
    # where one of the two tickers is missing data.
    common_dates = set.intersection(*(set(df[df["tic"] == t]["date"]) for t in df["tic"].unique()))
    df = df[df["date"].isin(common_dates)].sort_values(["date", "tic"]).reset_index(drop=True)
    print(f"  after date alignment: {len(df)} rows, {df['date'].nunique()} unique dates")

    df.to_csv(out_path, index=False)
    print(f"\n  wrote → {out_path}")


if __name__ == "__main__":
    main()
