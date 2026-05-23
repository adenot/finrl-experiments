"""BTC-numéraire metrics helpers.

The project's objective is to grow a BTC stack. Every evaluator (envs,
backtests, baselines, compare) consumes this module so the BTC-side
numbers are computed identically everywhere.

Two ways to construct a BTC-equivalent curve:

* From a USD-equity trail + the aligned BTC price series (back-tests).
* From the env's internal step state (envs, reward computation).

Both produce the same output: a curve normalised so the first value is
``1.0``, expressing "how many BTC-equivalents we own at time t versus
time 0".
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def btc_eq_curve(usd_values: Iterable[float],
                 btc_prices: Iterable[float]) -> np.ndarray:
    """Return the BTC-equivalent curve normalised to 1.0 at the start.

    ``usd_values`` and ``btc_prices`` must be the same length; element ``i``
    of each is the snapshot at the same bar. The output is dimensionless:
    a value of ``1.6`` means "1.6× as many BTC-equivalents as we started
    with."
    """
    usd = np.asarray(list(usd_values), dtype=np.float64)
    btc = np.asarray(list(btc_prices), dtype=np.float64)
    if usd.shape != btc.shape:
        raise ValueError(
            f"usd_values length {usd.shape} != btc_prices length {btc.shape}"
        )
    if usd.size == 0:
        return usd
    raw = usd / btc
    if raw[0] <= 0:
        raise ValueError("first usd/btc ratio is <= 0 — cannot normalise")
    return raw / raw[0]


def btc_max_drawdown(btc_curve: np.ndarray) -> float:
    """Max drawdown (percent) of a BTC-equivalent curve."""
    arr = np.asarray(btc_curve, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    peak = arr[0]
    max_dd = 0.0
    for v in arr:
        if v > peak:
            peak = v
        dd = (peak - v) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
    return float(max_dd)


def btc_cagr(btc_curve: np.ndarray, periods_per_year: float = 365.0) -> float:
    """Annualised growth rate (percent) of a BTC-equivalent curve.

    ``periods_per_year`` defaults to 365 because our equity trails are
    one entry per calendar day (crypto trades 7d/wk). Pass 252 for
    equity-market data if reused there.
    """
    arr = np.asarray(btc_curve, dtype=np.float64)
    if arr.size < 2 or arr[0] <= 0:
        return 0.0
    years = (arr.size - 1) / periods_per_year
    if years <= 0:
        return 0.0
    return float((arr[-1] / arr[0]) ** (1.0 / years) - 1.0) * 100.0


def btc_metrics(usd_values: Iterable[float],
                btc_prices: Iterable[float]) -> dict:
    """One-shot helper for results.json: returns btc_final / btc_max_dd / btc_cagr."""
    curve = btc_eq_curve(usd_values, btc_prices)
    return {
        "btc_final": float(curve[-1]) if curve.size else 0.0,
        "btc_max_drawdown": btc_max_drawdown(curve),
        "btc_cagr": btc_cagr(curve),
    }


def btc_prices_from_price_array(price_array: np.ndarray,
                                btc_index: int = 0) -> np.ndarray:
    """Slice the BTC column out of a (timesteps, num_assets) price_array.

    Default ``btc_index=0`` matches the convention used by
    ``shared.data_utils.df_to_arrays`` (tickers are sorted alphabetically:
    BTC first, then ETH). Pass an explicit index if the asset order ever
    changes.
    """
    if price_array.ndim != 2:
        raise ValueError(f"price_array must be 2-D, got {price_array.shape}")
    if not (0 <= btc_index < price_array.shape[1]):
        raise ValueError(
            f"btc_index {btc_index} out of range for price_array with "
            f"{price_array.shape[1]} assets"
        )
    return np.asarray(price_array[:, btc_index], dtype=np.float64)
