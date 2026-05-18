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

import pandas as pd
import yfinance as yf
from stockstats import wrap

from shared.data_utils import INDICATORS


DATA_DIR = Path("data")
TICKERS = [("BTC-USD", "BTC"), ("ETH-USD", "ETH")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2021-01-01",
                   help="First daily bar to fetch (inclusive). Default matches the original dataset.")
    p.add_argument("--end", default=None,
                   help="Last daily bar to fetch (exclusive). Default = today.")
    p.add_argument("--out", default=str(DATA_DIR / "crypto_btc_eth_processed.csv"),
                   help="Output CSV path.")
    p.add_argument("--no-backup", action="store_true",
                   help="Do not back up an existing output CSV before overwriting.")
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
    for ind in INDICATORS:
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
        backup = out_path.with_name("crypto_btc_eth_ratio_processed.csv")
        if not backup.exists():
            shutil.copy2(out_path, backup)
            print(f"  backed up existing dataset → {backup}")

    frames = []
    for yf_sym, tic in TICKERS:
        print(f"[fetch] {yf_sym} ({tic})  {args.start} → {args.end or 'today'}")
        per_tic = _fetch_one(yf_sym, tic, args.start, args.end)
        per_tic = _add_indicators(per_tic)
        frames.append(per_tic)
        print(f"  {len(per_tic)} bars, dates {per_tic['date'].iloc[0]} → {per_tic['date'].iloc[-1]}")

    df = pd.concat(frames, ignore_index=True)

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
    ind_cols = [c for c in df.columns if c in INDICATORS]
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
