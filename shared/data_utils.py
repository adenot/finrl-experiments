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
