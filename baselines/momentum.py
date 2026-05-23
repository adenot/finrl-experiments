"""Cross-sectional momentum benchmark — Experiment 5.3.

Classic time-series + cross-sectional momentum:
    - At every `freq` days, compute the lookback-window return for BTC and ETH.
    - Allocate 100% to the asset with the higher lookback return.
    - If *both* lookback returns are negative, sit in cash.
    - Otherwise hold the winner for the next `freq` days.

Why this benchmark: the ROADMAP names momentum as "the ugly winner of decades
of backtests" — if a learned policy can't beat a 3-line momentum rule on
risk-adjusted return, the experiment is not working yet. Same data, same
fees, same train/test split, and same walk-forward harness as the RL
experiments, so results are directly comparable to v1 / FinRL-X runs.

Runs as a standalone "agent" — no training, no SB3, deterministic.
Single seed (seed_0) is written for compatibility with the per-seed
results.json convention.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from shared.btc_metrics import btc_eq_curve, btc_max_drawdown, btc_cagr, btc_metrics
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from shared.runs import run_dir, save_results
from shared.walkforward import iter_windows


VERSION = "baselines"
INITIAL_CAPITAL = 1_000_000
BUY_COST = 0.001
SELL_COST = 0.001
TRADE_THRESHOLD = 0.005  # match env: >0.5% of equity is a "trade"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lookback", type=int, required=True,
                   help="Momentum lookback in days (30, 90, 365 are the canonical choices).")
    p.add_argument("--freq", type=int, default=7,
                   help="Rebalance cadence in days. Default 7 matches the v1 N=7 swing config.")
    p.add_argument("--exp", type=str, default=None,
                   help="Experiment id. If omitted, defaults to mom<lookback>-freq<freq>.")
    p.add_argument("--walkforward", action="store_true",
                   help="Run the walk-forward harness rather than the single split.")
    return p.parse_args()


def _max_drawdown(values):
    arr = np.asarray(values, dtype=np.float64)
    peak = np.maximum.accumulate(arr)
    return float(((peak - arr) / peak).max() * 100)


def _curve_metrics(values: list[float] | np.ndarray) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    total_return = (arr[-1] / arr[0] - 1) * 100
    daily = np.diff(arr) / arr[:-1]
    sharpe = float((daily.mean() / daily.std()) * np.sqrt(365)) if daily.std() > 0 else 0.0
    return {
        "total_return": float(total_return),
        "sharpe": sharpe,
        "max_drawdown": _max_drawdown(arr),
        "final": float(arr[-1]),
    }


def simulate_momentum(
    price_array: np.ndarray,
    lookback: int,
    freq: int,
    initial_capital: float = INITIAL_CAPITAL,
    buy_cost: float = BUY_COST,
    sell_cost: float = SELL_COST,
) -> dict:
    """Run the momentum strategy over a single price series.

    Returns a dict with daily equity values, target_weights (one per
    decision day, repeated to daily resolution), and trade instrumentation.
    """
    n_days, n_assets = price_array.shape
    cash = float(initial_capital)
    stocks = np.zeros(n_assets, dtype=np.float64)
    daily_values: list[float] = [cash]
    target_weights: list[float] = []
    trade_count = 0
    turnover = 0.0
    steps_in_market = 0

    t = 0  # current bar
    while t < n_days - 1:
        # Decide at t, execute at t+1 (no look-ahead at the decision bar).
        t += 1
        price = price_array[t]
        pre_equity = float(cash + (stocks * price).sum())

        # Compute lookback returns — need enough history. If not, sit in cash.
        if t >= lookback:
            past = price_array[t - lookback]
            momentum = (price / past) - 1.0
        else:
            momentum = np.full(n_assets, -np.inf)

        # Winner-take-all on positive momentum; cash if all non-positive.
        if (momentum > 0).any():
            winner = int(np.argmax(momentum))
            target_w = np.zeros(n_assets, dtype=np.float64)
            target_w[winner] = 1.0
            target_weights.append(float(target_w[0]))  # BTC weight for tracking
        else:
            target_w = np.zeros(n_assets, dtype=np.float64)
            target_weights.append(0.0)

        target_dollars = target_w * pre_equity
        current_dollars = stocks * price
        delta = target_dollars - current_dollars

        pre_stocks = stocks.copy()

        # Sell legs first to free cash, then buy.
        for i in np.where(delta < 0)[0]:
            if price[i] > 0:
                sell_qty = min(stocks[i], -delta[i] / price[i])
                stocks[i] -= sell_qty
                cash += price[i] * sell_qty * (1 - sell_cost)

        for i in np.where(delta > 0)[0]:
            if price[i] > 0:
                max_buy_dollars = cash / (1 + buy_cost)
                buy_dollars = min(float(delta[i]), max_buy_dollars)
                if buy_dollars <= 0:
                    continue
                buy_qty = buy_dollars / price[i]
                stocks[i] += buy_qty
                cash -= buy_dollars * (1 + buy_cost)

        delta_notional = np.abs((stocks - pre_stocks) * price)
        turnover += float(delta_notional.sum())
        if pre_equity > 0 and float(delta_notional.max()) > TRADE_THRESHOLD * pre_equity:
            trade_count += 1

        post_value = float(cash + (stocks * price).sum())
        daily_values.append(post_value)
        if float((stocks * price).sum()) > 1e-9:
            steps_in_market += 1

        # Hold (freq - 1) more days without rebalancing.
        held = 1
        while held < freq and t < n_days - 1:
            t += 1
            held += 1
            price = price_array[t]
            held_value = float(cash + (stocks * price).sum())
            daily_values.append(held_value)
            if float((stocks * price).sum()) > 1e-9:
                steps_in_market += 1

    total_decision_days = max(1, len(daily_values) - 1)
    return {
        "values": daily_values,
        "target_weights": target_weights,
        "trades": int(trade_count),
        "turnover": float(turnover),
        "time_in_market": float(steps_in_market / total_decision_days),
    }


def _print_one(res: dict, header: str, bh_return: float | None = None) -> None:
    print(header)
    if "btc_final" in res:
        print(f"  BTC stack:      {res['btc_final']:.4f}  (1.0 = HODL BTC,  CAGR {res['btc_cagr']:+.2f}%)")
        print(f"  BTC MaxDD:      {res['btc_max_drawdown']:.2f}%")
    print(f"  Return (USD):   {res['total_return']:+.2f}%")
    if bh_return is not None:
        print(f"  Buy & hold:     {bh_return:+.2f}%")
    print(f"  Sharpe:         {res['sharpe']:.2f}")
    print(f"  Max drawdown:   {res['max_drawdown']:.2f}%")
    print(f"  Final:          ${res['final']:,.0f}")
    print(f"  Trades:         {res['trades']}")
    print(f"  Turnover:       ${res['turnover']:,.0f}")
    print(f"  Time in market: {res['time_in_market'] * 100:.1f}%")


def _plot_single(values, test_price, out_path: Path, label: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(values, label=label, linewidth=1.5)
    bh = [values[0] * test_price[i, 0] / test_price[0, 0] for i in range(len(test_price))]
    ax.plot(bh, label="Buy & Hold", linewidth=1.5, linestyle="--")
    ax.axhline(y=values[0], color="gray", linestyle=":", alpha=0.5)
    ax.set_title(f"{label} — BTC/ETH momentum")
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def _run_single(lookback: int, freq: int, exp: str) -> dict:
    df = load_data()
    train_df, test_df = split_data(df)
    train_price, _ = df_to_arrays(train_df, INDICATORS)
    test_price, _ = df_to_arrays(test_df, INDICATORS)
    bh_return = (test_price[-1, 0] / test_price[0, 0] - 1) * 100

    # Prepend training prices so the first decision in test has full lookback
    # history available (otherwise the first ~lookback days are forced to cash).
    full_price = np.vstack([train_price, test_price])
    warmup = lookback
    sim = simulate_momentum(full_price[-(len(test_price) + warmup):],
                            lookback=lookback, freq=freq)

    # Strip the warmup days so metrics are computed on the test window only.
    # During warmup the strategy is forced to cash, which would dilute Sharpe
    # without changing return/MaxDD (return is flat in cash).
    raw_values = sim["values"]
    if len(raw_values) > warmup:
        values = raw_values[warmup:]
    else:
        values = raw_values
    # Drop decision-day weights that fell entirely inside the warmup window.
    decisions_in_warmup = warmup // freq
    target_weights = sim["target_weights"][decisions_in_warmup:]

    # BTC-numéraire: BTC prices for the test window only — same length as `values`.
    btc_prices_for_curve = test_price[:, 0][: len(values)]
    btc_curve = btc_eq_curve(values, btc_prices_for_curve)

    res = _curve_metrics(values)
    res.update(btc_metrics(values, btc_prices_for_curve))
    res.update({
        "version": VERSION,
        "exp": exp,
        "seed": 0,
        "lookback": lookback,
        "freq": freq,
        "trades": sim["trades"],
        "turnover": sim["turnover"],
        "time_in_market": sim["time_in_market"],
        "values": values,
        "target_weights": target_weights,
        "btc_prices": btc_prices_for_curve.tolist(),
        "btc_values": btc_curve.tolist(),
    })

    out_dir = run_dir(VERSION, exp=exp, seed=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    _print_one(res, header=f"[momentum] exp={exp} lookback={lookback} freq={freq}",
               bh_return=bh_return)
    _plot_single(sim["values"], test_price, out_dir / "backtest.png",
                 label=f"Momentum L={lookback} F={freq}")
    save_results(out_dir / "results.json", res)
    print(f"  Chart:          {out_dir / 'backtest.png'}")
    print(f"  Results:        {out_dir / 'results.json'}")
    return res


def _run_walkforward(lookback: int, freq: int, exp: str) -> dict:
    df = load_data()
    chained: list[float] = [INITIAL_CAPITAL]
    chained_btc: list[float] = [1.0]
    last_capital = float(INITIAL_CAPITAL)
    last_btc_stack = 1.0
    per_window: list[dict] = []

    all_dates = pd.to_datetime(sorted(df["date"].unique()))
    full_price_all, _ = df_to_arrays(df, INDICATORS)
    date_to_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(all_dates)}

    for w, (tr, te) in enumerate(iter_windows(df)):
        # Find the global start index of this test window so we have proper
        # lookback history (the window iterator slices per-window only).
        te_first_date = te["date"].iloc[0]
        te_start_idx = date_to_idx[te_first_date]
        # Take `lookback` days of pre-window history + the test segment itself.
        seg_start = max(0, te_start_idx - lookback)
        te_dates = pd.to_datetime(sorted(te["date"].unique()))
        te_end_idx = date_to_idx[te_dates[-1].strftime("%Y-%m-%d")] + 1
        segment = full_price_all[seg_start:te_end_idx]

        sim = simulate_momentum(segment, lookback=lookback, freq=freq)
        # The first `lookback` daily values are warmup — discard them so the
        # chained equity reflects only the test segment.
        warmup = te_start_idx - seg_start  # number of warmup daily bars
        values = sim["values"][warmup:] if warmup < len(sim["values"]) else sim["values"]
        window_btc_prices = full_price_all[te_start_idx:te_end_idx, 0][: len(values)]

        # Re-anchor to last_capital so the chained curve compounds correctly.
        if len(values) >= 2:
            scaled_first = values[0]
            scale = last_capital / scaled_first
            scaled = [v * scale for v in values]
            chained.extend(scaled[1:])
            last_capital = float(scaled[-1])

            window_btc_curve = btc_eq_curve(values, window_btc_prices)
            scaled_btc = window_btc_curve * (last_btc_stack / window_btc_curve[0])
            chained_btc.extend(scaled_btc[1:].tolist())
            last_btc_stack = float(scaled_btc[-1])
        per_window.append({"window": w, "trades": sim["trades"],
                           "turnover": sim["turnover"],
                           "time_in_market": sim["time_in_market"]})

    if not per_window:
        raise SystemExit("No walk-forward windows produced — check data.")

    metrics = _curve_metrics(chained)
    chained_btc_arr = np.asarray(chained_btc, dtype=np.float64)
    agg = {
        "version": VERSION,
        "exp": exp,
        "seed": 0,
        "lookback": lookback,
        "freq": freq,
        "walkforward": True,
        "n_windows": len(per_window),
        "trades": int(sum(r["trades"] for r in per_window)),
        "turnover": float(sum(r["turnover"] for r in per_window)),
        "time_in_market": float(np.mean([r["time_in_market"] for r in per_window])),
        "values": chained,
        "btc_values": chained_btc,
        "btc_final": float(chained_btc_arr[-1]),
        "btc_max_drawdown": btc_max_drawdown(chained_btc_arr),
        "btc_cagr": btc_cagr(chained_btc_arr),
        **metrics,
    }

    out_dir = run_dir(VERSION, exp=exp)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg_path = out_dir / "walkforward_seed_0.json"
    save_results(agg_path, agg)
    _print_one(agg, header=f"[momentum] walk-forward exp={exp} lookback={lookback} freq={freq}"
                          f" ({len(per_window)} windows)")
    print(f"  Aggregate:      {agg_path}")
    return agg


def main():
    args = parse_args()
    exp = args.exp or f"5.3-mom{args.lookback}-freq{args.freq}"
    if args.walkforward:
        _run_walkforward(args.lookback, args.freq, exp)
    else:
        _run_single(args.lookback, args.freq, exp)


if __name__ == "__main__":
    main()
