"""Perfect-foresight oracle ceiling for the discrete allocator.

Computes the **upper bound** any discrete {all-asset_i, cash} policy can reach
under a given decision cadence on the walk-forward OOS chain. At the start of
every ``decision_freq``-day block the oracle looks ahead and picks the single
asset (or cash) that maximises the block's return, then holds it. Because each
block's growth multiplier is independent, greedily maximising USD value per
block is optimal for the chained BTC stack too (BTC price at block-end is fixed
regardless of the choice).

This is the line above which no real policy can go without either intra-block
oracular timing or a wider asset universe — so it tells us how much headroom a
trained agent has, and whether widening the universe (e.g. +BNB) lifts the
ceiling at all.

Usage::

    python -m oracle_ceiling --data-path data/crypto_btc_eth_sol_bnb_processed.csv \\
        --decision-freq 30 --train-years 4
"""

from __future__ import annotations

import argparse

import numpy as np

from shared.btc_metrics import btc_cagr, btc_eq_curve, btc_max_drawdown
from shared.data_utils import (
    INDICATORS, btc_column_index, df_to_arrays, load_data,
)
from shared.walkforward import iter_windows


def oracle_window(price: np.ndarray, btc_index: int, decision_freq: int,
                  start_value: float, start_btc_stack: float
                  ) -> tuple[list[float], np.ndarray, int]:
    """Greedy perfect-foresight allocation over one test window.

    Returns (daily USD values, daily BTC-equiv curve scaled to start_btc_stack,
    trade count). ``daily_values`` excludes the seed point so windows chain
    without double-counting the boundary bar.
    """
    n = price.shape[0]
    n_assets = price.shape[1]
    value = start_value
    daily_values: list[float] = []
    daily_btc_prices: list[float] = []
    trades = 0
    prev_choice = None  # None == start (no position)

    t = 0
    while t < n - 1:
        h = min(decision_freq, n - 1 - t)
        # Multiplier for holding each asset over [t, t+h]; cash == 1.0.
        mults = price[t + h] / price[t]  # shape (n_assets,)
        best_asset = int(np.argmax(mults))
        choice = best_asset if mults[best_asset] > 1.0 else n_assets  # n_assets == cash
        if choice != prev_choice:
            trades += 1
        prev_choice = choice

        # Walk the block day-by-day so the equity trail stays daily-resolution.
        for k in range(1, h + 1):
            if choice < n_assets:
                value *= price[t + k, choice] / price[t + k - 1, choice]
            # cash: value unchanged
            daily_values.append(value)
            daily_btc_prices.append(float(price[t + k, btc_index]))
        t += h

    btc_curve = btc_eq_curve(daily_values, daily_btc_prices)
    btc_curve = btc_curve * (start_btc_stack / btc_curve[0])
    return daily_values, btc_curve, trades


def oracle_ceiling(data_path: str, decision_freq: int, train_years: int) -> dict:
    df = load_data(data_path)
    btc_index = btc_column_index(df)
    chained_btc: list[float] = [1.0]
    last_value = 1_000_000.0
    last_btc_stack = 1.0
    total_trades = 0
    n_windows = 0

    for w, (_tr, te) in enumerate(iter_windows(df, train_years=train_years)):
        price, _ = df_to_arrays(te, INDICATORS)
        daily_values, btc_curve, trades = oracle_window(
            price, btc_index, decision_freq, last_value, last_btc_stack,
        )
        chained_btc.extend(btc_curve[1:].tolist())
        last_btc_stack = float(btc_curve[-1])
        last_value = float(daily_values[-1])
        total_trades += trades
        n_windows += 1
        print(f"  window {w}: btc_mult {btc_curve[-1]/btc_curve[0]:.3f}  trades {trades}")

    arr = np.asarray(chained_btc, dtype=np.float64)
    years = (arr.size - 1) / 365.0
    return {
        "n_windows": n_windows,
        "decision_freq": decision_freq,
        "train_years": train_years,
        "btc_final": float(arr[-1]),
        "btc_cagr": btc_cagr(arr),
        "btc_max_drawdown": btc_max_drawdown(arr),
        "trades": total_trades,
        "trades_per_year": float(total_trades / years) if years > 0 else 0.0,
        "years": years,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", required=True)
    p.add_argument("--decision-freq", type=int, default=30)
    p.add_argument("--train-years", type=int, default=4)
    args = p.parse_args()

    res = oracle_ceiling(args.data_path, args.decision_freq, args.train_years)
    print()
    print(f"Oracle ceiling ({res['n_windows']} windows, {res['years']:.1f}yr OOS, "
          f"decision_freq={res['decision_freq']}):")
    print(f"  BTC final:        {res['btc_final']:.3f}")
    print(f"  BTC-CAGR:         {res['btc_cagr']:+.2f}%")
    print(f"  BTC max drawdown: {res['btc_max_drawdown']:.2f}%")
    print(f"  Trades:           {res['trades']}  ({res['trades_per_year']:.1f}/yr)")


if __name__ == "__main__":
    main()
