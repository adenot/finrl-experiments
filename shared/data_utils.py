"""Utilities for loading and preparing data for CryptoEnv."""

import pandas as pd
import numpy as np

# Stockstats-native per-asset indicators. These match column names stockstats
# can compute directly via `wrap(df)[name]`.
STOCKSTATS_INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30",
    "cci_30", "dx_30", "close_30_sma", "close_60_sma",
]

# Phase B.2 + B.3 (added 2026-05-23) — features computed in build_dataset.py
# after stockstats has run, not by stockstats itself:
#   eth_btc_log     — cross-asset log(ETH/BTC), same value on both ticker rows
#   eth_btc_mom_30  — cross-asset, 30-day momentum of eth_btc_log
#   dd_from_90_ath  — per-asset drawdown from a rolling 90-day all-time high
#   regime_50sma    — per-asset sign(close - 50d SMA), {-1, 0, 1}
PHASE_B_INDICATORS = [
    "eth_btc_log", "eth_btc_mom_30",
    "dd_from_90_ath", "regime_50sma",
]

# Public alias: env / backtest / compare consume this list. Order is fixed
# because tech_scale and policy networks slot features by index.
INDICATORS = STOCKSTATS_INDICATORS + PHASE_B_INDICATORS

# Phase E.18 (added 2026-05-24) — research-backed extra features, computed in
# build_dataset.py under --ext-features. Only present in the *extended* dataset
# (crypto_btc_eth_sol_ext_processed.csv); the base CSVs never carry these
# columns, so get_indicators() below falls back to the base INDICATORS for them.
#   vol_30          — per-asset 30d realized volatility (std of daily log-returns)
#   ret_14          — per-asset 14-day log-return (momentum)
#   sol_btc_log     — cross-asset log(SOL/BTC) (the SOL analogue of eth_btc_log,
#                     which the 3-asset universe was previously missing)
#   sol_btc_mom_30  — cross-asset 30-day momentum of sol_btc_log
EXT_EXTRA_INDICATORS = ["vol_30", "ret_14", "sol_btc_log", "sol_btc_mom_30"]

# Phase E.25 (added 2026-05-29) — cross-market MACRO regime features, built by
# data/add_macro_features.py and broadcast onto every ticker row per date (like
# eth_btc_log). Only present in the *macro* dataset
# (crypto_btc_eth_sol_macro_processed.csv); base/ext CSVs never carry them, so
# get_indicators() falls back to their own feature sets. Genuinely orthogonal to
# crypto price history — the first "new signal source" wave.
#   qqq_mom_30  — 30d log-return of QQQ (Nasdaq-100): macro risk momentum
#   dxy_mom_30  — 30d log-return of DXY (US dollar): risk-off proxy
#   vix_lvl     — VIX close: fear/volatility regime gauge
MACRO_INDICATORS = ["qqq_mom_30", "dxy_mom_30", "vix_lvl"]

# Superset, fixed order. get_indicators() returns the subset present in a given
# df, so the column→state-index mapping stays stable per dataset.
EXT_INDICATORS = INDICATORS + EXT_EXTRA_INDICATORS + MACRO_INDICATORS


def get_indicators(df: pd.DataFrame) -> list[str]:
    """Self-describing indicator list: the fixed-order subset of the superset
    that is actually present as columns in ``df``.

    For a base dataset (no E.18 columns) this returns exactly ``INDICATORS`` in
    the original order — byte-identical behavior to passing ``INDICATORS`` —
    so previously-trained models keep their feature layout. For the extended
    dataset it returns ``EXT_INDICATORS``. Train and backtest therefore stay in
    sync automatically from the dataset alone, with no extra flag to thread."""
    cols = set(df.columns)
    return [c for c in EXT_INDICATORS if c in cols]

TRAIN_END = "2025-02-11"
TEST_START = "2025-02-12"


DEFAULT_DATA_PATH = "data/crypto_btc_eth_processed.csv"


def load_data(path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def df_to_arrays(
    data: pd.DataFrame, indicators: list[str] = INDICATORS
) -> tuple[np.ndarray, np.ndarray]:
    """Convert DataFrame to price_array and tech_array for CryptoEnv.

    Returns:
        price_array: shape (timesteps, num_assets)
        tech_array:  shape (timesteps, num_assets * num_indicators)
    """
    dates = sorted(data["date"].unique())
    tickers = sorted(data["tic"].unique())

    price_array = np.zeros((len(dates), len(tickers)))
    tech_array = np.zeros((len(dates), len(tickers) * len(indicators)))

    for i, date in enumerate(dates):
        day = data[data["date"] == date]
        for j, tic in enumerate(tickers):
            row = day[day["tic"] == tic]
            price_array[i, j] = row["close"].values[0]
            for k, ind in enumerate(indicators):
                tech_array[i, j * len(indicators) + k] = row[ind].values[0]

    return price_array, tech_array


def btc_column_index(df: pd.DataFrame, btc_tic: str = "BTC") -> int:
    """Index of BTC in the alphabetically-sorted ticker list.

    ``df_to_arrays`` lays out assets by ``sorted(df['tic'].unique())``, so the
    column position of BTC depends on the rest of the universe. For BTC/ETH and
    BTC/ETH/SOL this is 0, but adding BNB pushes BTC to index 1
    (BNB, BTC, ETH, SOL). The env uses this index for the BTC-numéraire reward
    and the discrete action mapping, so it must be derived from the data, not
    assumed to be 0.
    """
    tickers = sorted(df["tic"].unique())
    if btc_tic not in tickers:
        raise ValueError(f"{btc_tic} not found in tickers {tickers}")
    return tickers.index(btc_tic)


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and test sets."""
    train = df[df["date"] <= TRAIN_END].copy()
    test = df[df["date"] >= TEST_START].copy()
    return train, test
