"""Utilities for loading and preparing data for CryptoEnv."""

import pandas as pd
import numpy as np

INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30",
    "cci_30", "dx_30", "close_30_sma", "close_60_sma",
]

TRAIN_END = "2025-02-11"
TEST_START = "2025-02-12"


def load_data(path: str = "data/crypto_btc_eth_processed.csv") -> pd.DataFrame:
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


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and test sets."""
    train = df[df["date"] <= TRAIN_END].copy()
    test = df[df["date"] >= TEST_START].copy()
    return train, test
