"""E.24a — no-RL pre-screen for the hybrid trend-filter overlay.

The pure-RL frontier (E.16–E.23) left two unsolved constraints: the E.17 signal
is regime-fragile (great on 2024–26, below HODL on 2023–26) and its 36.6% BTC
drawdown is a floor for reward shaping (E.19). Both are the same failure — the
policy can't tell when it's in a bad macro regime and should be flat.

Before spending compute on an RL retrain, this script answers the cheap question:
**is a *deterministic* trend/cash overlay already regime-robust in BTC terms?**
i.e. does it end > 1.0 BTC with < 36.6% drawdown across the full 2020–2026 history
(which includes the 2022 bear E.17 never saw), AND on the favorable 2024–26 and
the harder 2023–26 sub-periods? If a dumb trend filter carries the
regime-robustness the RL lacks, layering RL asset-selection on top of it (only in
risk-on) is worth the retrain (E.24b).

No SB3 / sb3-contrib — pure numpy/pandas, runs in seconds on the small box.
All strategies: BTC-numéraire, 20 bps round-trip fees, monthly (freq=30) cadence
to match E.17, spot-only (no shorts/leverage).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from shared.btc_metrics import btc_eq_curve, btc_max_drawdown, btc_cagr
from shared.data_utils import load_data, df_to_arrays, get_indicators, btc_column_index

INITIAL_CAPITAL = 1_000_000.0
BUY_COST = 0.001
SELL_COST = 0.001
TRADE_THRESHOLD = 0.005  # >0.5% of equity is a "trade" (matches env / momentum.py)


# --------------------------------------------------------------------------
# Strategy decision rules. Each returns a target asset-weight vector (one-hot
# or all-zero=cash) given the info available at decision bar t.
# --------------------------------------------------------------------------
def make_strategies(price_array: np.ndarray, btc_close: np.ndarray,
                    sma: np.ndarray, sel_lookback: int, btc_index: int):
    n_assets = price_array.shape[1]

    def hodl_btc(t):
        w = np.zeros(n_assets)
        w[btc_index] = 1.0
        return w

    def btc_trend(t):
        w = np.zeros(n_assets)
        if btc_close[t] > sma[t]:
            w[btc_index] = 1.0
        return w  # else all-cash

    def _best_asset(t):
        past = price_array[t - sel_lookback]
        ret = price_array[t] / np.where(past > 0, past, np.nan) - 1.0
        return int(np.nanargmax(ret)), ret

    def best3_trend(t):
        w = np.zeros(n_assets)
        if btc_close[t] > sma[t]:  # risk-on per the market-leader trend
            winner, _ = _best_asset(t)
            w[winner] = 1.0
        return w  # risk-off → cash

    def best3_mom(t):
        w = np.zeros(n_assets)
        winner, ret = _best_asset(t)
        if ret[winner] > 0:  # only hold if the best asset has positive momentum
            w[winner] = 1.0
        return w  # else cash

    def altrot_else_btc(t):
        """BTC-safe rotation: hold the best asset of {BTC,ETH,SOL} by trailing
        return, BUT fall back to BTC (the numéraire, 0 BTC-drawdown) rather than
        cash whenever an alt isn't clearly winning. In BTC terms BTC is the safe
        asset — this only deviates into an alt when it's outperforming BTC, so it
        can't lose the BTC race by sitting in cash through a BTC rally. Closest
        deterministic proxy for what the discrete RL *should* do."""
        w = np.zeros(n_assets)
        winner, ret = _best_asset(t)
        # Switch to an alt only if it beats BTC's own trailing return; else BTC.
        if winner != btc_index and ret[winner] > ret[btc_index]:
            w[winner] = 1.0
        else:
            w[btc_index] = 1.0
        return w

    def altrot_trend_btc(t):
        """As altrot_else_btc, but additionally require market risk-on
        (BTC > SMA) before holding any alt; in risk-off, hold BTC. Tests whether
        the trend gate adds anything once the fallback is BTC instead of cash."""
        w = np.zeros(n_assets)
        if btc_close[t] > sma[t]:
            winner, ret = _best_asset(t)
            if winner != btc_index and ret[winner] > ret[btc_index]:
                w[winner] = 1.0
            else:
                w[btc_index] = 1.0
        else:
            w[btc_index] = 1.0
        return w

    return {
        "HODL_BTC": hodl_btc,
        "BTC_trend": btc_trend,
        "Best3_trend": best3_trend,
        "Best3_mom": best3_mom,
        "AltRot_else_BTC": altrot_else_btc,
        "AltRot_trend_BTC": altrot_trend_btc,
    }


def simulate(price_array: np.ndarray, strategy, freq: int, t0: int):
    """Run a deterministic strategy continuously from bar t0 to the end.

    Returns (values, dates_idx, trade_flags) aligned bar-for-bar:
      values[i]     — USD equity at the bar price_array row dates_idx[i]
      trade_flags[i]— True iff a rebalance fired at that bar (decision bars only)
    Decide at t using info ≤ t, execute at price[t], hold freq-1 bars (mirrors
    baselines/momentum.py and the env's macro-step).
    """
    T, n_assets = price_array.shape
    cash = INITIAL_CAPITAL
    stocks = np.zeros(n_assets, dtype=np.float64)
    values: list[float] = []
    dates_idx: list[int] = []
    trade_flags: list[bool] = []

    t = t0
    first = True
    while t < T:
        price = price_array[t]
        pre_equity = INITIAL_CAPITAL if first else float(cash + (stocks * price).sum())
        first = False
        target_w = strategy(t)
        target_dollars = target_w * pre_equity
        current_dollars = stocks * price
        delta = target_dollars - current_dollars
        pre_stocks = stocks.copy()

        for i in np.where(delta < 0)[0]:
            if price[i] > 0:
                sell_qty = min(stocks[i], -delta[i] / price[i])
                stocks[i] -= sell_qty
                cash += price[i] * sell_qty * (1 - SELL_COST)
        for i in np.where(delta > 0)[0]:
            if price[i] > 0:
                max_buy = cash / (1 + BUY_COST)
                buy_dollars = min(float(delta[i]), max_buy)
                if buy_dollars <= 0:
                    continue
                buy_qty = buy_dollars / price[i]
                stocks[i] += buy_qty
                cash -= buy_dollars * (1 + BUY_COST)

        delta_notional = np.abs((stocks - pre_stocks) * price)
        traded = pre_equity > 0 and float(delta_notional.max()) > TRADE_THRESHOLD * pre_equity
        values.append(float(cash + (stocks * price).sum()))
        dates_idx.append(t)
        trade_flags.append(bool(traded))

        held = 1
        while held < freq and t < T - 1:
            t += 1
            held += 1
            price = price_array[t]
            values.append(float(cash + (stocks * price).sum()))
            dates_idx.append(t)
            trade_flags.append(False)
        t += 1

    return np.asarray(values), np.asarray(dates_idx), np.asarray(trade_flags)


def slice_metrics(values, dates_idx, trade_flags, btc_prices_full, dates,
                  start: str, end: str | None) -> dict | None:
    """BTC-numéraire metrics over [start, end) re-normalised to 1.0 at the slice."""
    bar_dates = dates[dates_idx]
    mask = bar_dates >= pd.Timestamp(start)
    if end is not None:
        mask &= bar_dates < pd.Timestamp(end)
    if mask.sum() < 2:
        return None
    v = values[mask]
    btc_p = btc_prices_full[dates_idx[mask]]
    curve = btc_eq_curve(v, btc_p)
    yrs = mask.sum() / 365.0
    trades = int(trade_flags[mask].sum())
    return {
        "btc_final": float(curve[-1]),
        "btc_cagr": btc_cagr(curve),
        "btc_maxdd": btc_max_drawdown(curve),
        "trades_per_year": float(trades / yrs) if yrs > 0 else 0.0,
        "n_days": int(mask.sum()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default="data/crypto_btc_eth_sol_processed.csv")
    p.add_argument("--freq", type=int, default=30, help="Decision cadence (days). 30 = monthly, matches E.17.")
    p.add_argument("--sel-lookback", type=int, default=30, help="Trailing-return window for best-asset selection.")
    p.add_argument("--sma", type=int, nargs="+", default=[100, 200], help="Trend-filter SMA window(s).")
    args = p.parse_args()

    df = load_data(args.data_path)
    inds = get_indicators(df)
    price_array, _ = df_to_arrays(df, inds)
    btc_index = btc_column_index(df)
    dates = pd.to_datetime(sorted(df["date"].unique()))
    btc_close = price_array[:, btc_index].astype(np.float64)
    btc_prices_full = btc_close

    tickers = sorted(df["tic"].unique())
    print(f"Universe: {tickers}  (BTC index {btc_index})")
    print(f"Data: {dates[0].date()} → {dates[-1].date()}  ({len(dates)} days)")
    print(f"Cadence freq={args.freq}d, selection lookback={args.sel_lookback}d, fees 20bps round-trip\n")

    periods = [
        ("full (post-warmup)", None, None),   # filled per-strategy from t0
        ("2024-04→end (E.17 chain)", "2024-04-01", None),
        ("2023-04→end (E.21 chain)", "2023-04-01", None),
        ("2021-11→2023-01 (bear)", "2021-11-01", "2023-01-01"),
    ]

    # SMA(N) for each requested N; the all-cash/HODL strategies ignore it.
    sma_by_n = {n: pd.Series(btc_close).rolling(n).mean().to_numpy() for n in args.sma}

    def run_and_report(name, strat, t0):
        values, didx, tflags = simulate(price_array, strat, args.freq, t0)
        rows = []
        for label, s, e in periods:
            if s is None:  # full = from the strategy's own start date
                s = dates[didx[0]].strftime("%Y-%m-%d")
            m = slice_metrics(values, didx, tflags, btc_prices_full, dates, s, e)
            rows.append((label, m))
        print(f"### {name}")
        hdr = f"  {'period':28s} {'BTC':>7s} {'CAGR':>9s} {'MaxDD':>7s} {'trd/yr':>7s}"
        print(hdr)
        for label, m in rows:
            if m is None:
                print(f"  {label:28s}   (insufficient data)")
                continue
            flag = "  <<" if (m["btc_final"] > 1.0 and m["btc_maxdd"] < 36.6) else ""
            print(f"  {label:28s} {m['btc_final']:7.3f} {m['btc_cagr']:+8.2f}% "
                  f"{m['btc_maxdd']:6.1f}% {m['trades_per_year']:7.1f}{flag}")
        print()

    # HODL_BTC and Best3_mom don't need an SMA; report once.
    strat_fns = make_strategies(price_array, btc_close, np.full_like(btc_close, np.nan),
                                args.sel_lookback, btc_index)
    t0_base = args.sel_lookback + 1
    run_and_report("HODL_BTC (reference)", strat_fns["HODL_BTC"], t0_base)
    run_and_report("Best3_mom (no trend gate)", strat_fns["Best3_mom"], t0_base)
    run_and_report("AltRot_else_BTC (BTC-safe, no SMA)", strat_fns["AltRot_else_BTC"], t0_base)

    # Trend-gated strategies, one block per SMA window.
    for n in args.sma:
        sfns = make_strategies(price_array, btc_close, sma_by_n[n], args.sel_lookback, btc_index)
        t0 = max(n, args.sel_lookback) + 1
        run_and_report(f"BTC_trend (SMA{n})", sfns["BTC_trend"], t0)
        run_and_report(f"Best3_trend (SMA{n})", sfns["Best3_trend"], t0)
        run_and_report(f"AltRot_trend_BTC (SMA{n})", sfns["AltRot_trend_BTC"], t0)

    print("Legend: '<<' marks period where strategy ends > 1.0 BTC AND MaxDD < 36.6% "
          "(the E.17 floor). The premise holds if a trend-gated strategy earns '<<' "
          "on the full chain AND both sub-periods — i.e. it is regime-robust where E.17 is not.")


if __name__ == "__main__":
    main()
