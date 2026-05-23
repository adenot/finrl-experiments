"""Consensus rule: position only when v1 N=7 and momentum L=90 agree.

At each weekly decision day t, both strategies emit a discrete signal in
{long BTC, long ETH, cash}. The consensus rule takes the same direction
when both agree, and goes to cash on any disagreement. Hypothesis:
agreement is a higher-confidence signal — drawdown drops materially,
trade count drops, return takes a small hit.

Two signal sources:
  - Momentum L=90 F=7: deterministic, computed directly from prices.
  - FinRL v1 N=7: loaded from a trained model, run through the env,
    coerced from continuous holdings to a discrete signal by the rule
    "argmax weight if max-weight > THRESHOLD, else cash".

Runs single-split or walk-forward; saves results.json in the same shape
as backtest.py so report.py / compare.py pick it up.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from finrl_v1.env_crypto import CryptoEnv
from shared.btc_metrics import btc_eq_curve, btc_max_drawdown, btc_cagr, btc_metrics
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from shared.runs import run_dir, save_results
from shared.walkforward import iter_windows


VERSION = "baselines"
INITIAL_CAPITAL = 1_000_000
BUY_COST = 0.001
SELL_COST = 0.001
TRADE_THRESHOLD = 0.005
WEIGHT_THRESHOLD = 0.6  # min weight in a single asset to count as a "directional" signal


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mom-lookback", type=int, default=90)
    p.add_argument("--mom-freq", type=int, default=7)
    p.add_argument("--v1-exp", type=str, default="2.4-N7",
                   help="Exp id of the trained v1 model used for the consensus signal.")
    p.add_argument("--v1-wf-exp", type=str, default="2.4-N7-wf",
                   help="Walk-forward exp id of v1.")
    p.add_argument("--v1-seed", type=int, default=0)
    p.add_argument("--v1-freq", type=int, default=7,
                   help="Must match decision_freq used at training time.")
    p.add_argument("--mode", choices=["strict", "loose"], default="strict",
                   help="strict = both agree or cash. loose = either directional "
                        "is fine, only direct BTC-vs-ETH contradiction forces cash.")
    p.add_argument("--exp", type=str, default=None,
                   help="Output exp id. Default = consensus-v1N7-momL{lb}F{f}")
    p.add_argument("--walkforward", action="store_true")
    return p.parse_args()


# ----- signal extractors --------------------------------------------------

def momentum_signals(price_array: np.ndarray, lookback: int, freq: int,
                     initial_offset: int = 0) -> list[tuple[int, str]]:
    """Return [(day_index, signal)] at each weekly decision day.

    ``initial_offset`` shifts where the weekly cadence starts so that mom
    decisions can be made to line up with another strategy's decision
    cadence (e.g. v1's, which naturally starts at index 1 of its env).
    """
    n_days, n_assets = price_array.shape
    signals: list[tuple[int, str]] = []
    t = initial_offset
    while t < n_days - 1:
        t += 1
        if t >= lookback:
            past = price_array[t - lookback]
            mom = price_array[t] / past - 1.0
            if (mom > 0).any():
                winner = int(np.argmax(mom))
                sig = "BTC" if winner == 0 else "ETH"
            else:
                sig = "cash"
        else:
            sig = "cash"
        signals.append((t, sig))
        # Advance freq-1 more days without rebalancing.
        held = 1
        while held < freq and t < n_days - 1:
            t += 1
            held += 1
    return signals


def v1_signals(price_array: np.ndarray, tech_array: np.ndarray,
               tech_scale: np.ndarray, model: PPO, freq: int) -> list[tuple[int, str]]:
    """Run v1 model through the env; return [(day_index, signal)] at each decision day."""
    env = CryptoEnv(
        config={"price_array": price_array, "tech_array": tech_array, "tech_scale": tech_scale},
        lookback=1, initial_capital=INITIAL_CAPITAL,
        buy_cost_pct=BUY_COST, sell_cost_pct=SELL_COST,
        decision_freq=freq,
    )
    state, _ = env.reset()
    signals: list[tuple[int, str]] = []
    done = False
    while not done:
        action, _ = model.predict(state, deterministic=True)
        state, _, done, _, _ = env.step(action)
        # The rebalance happened at the START of the macro-step. After step,
        # env.time is the END of the hold period; the decision bar was
        # decision_bar = env.time - (freq - 1). Align to that index so the
        # signal day matches momentum's (which records at the decision bar).
        decision_bar = max(env.time - (freq - 1), env.lookback - 1)
        price_dec = price_array[decision_bar]
        equity_dec = float(env.cash + (env.stocks * price_dec).sum())
        if equity_dec <= 0:
            signals.append((decision_bar, "cash"))
            continue
        weights = (env.stocks * price_dec) / equity_dec
        max_w = float(weights.max())
        if max_w < WEIGHT_THRESHOLD:
            sig = "cash"
        else:
            sig = "BTC" if int(np.argmax(weights)) == 0 else "ETH"
        signals.append((decision_bar, sig))
    return signals


# ----- consensus simulator -----------------------------------------------

def _consensus_decision(m: str, v: str, mode: str) -> str:
    """Combine two signals (BTC/ETH/cash) into a consensus action.

    strict: both must agree; otherwise cash.
    loose:  the directional one wins as long as there is no direct
            BTC-vs-ETH contradiction. cash + directional → take the
            directional. BTC vs ETH (or vice versa) → cash.
    """
    if mode == "strict":
        return m if m == v else "cash"
    # loose
    if m == v:
        return m
    if m == "cash":
        return v
    if v == "cash":
        return m
    # m and v are both directional but disagree (BTC vs ETH).
    return "cash"


def simulate_consensus(price_array: np.ndarray, mom_sigs: list, v1_sigs: list,
                       freq: int, mode: str = "strict") -> dict:
    """Trade the consensus signal weekly. mom_sigs and v1_sigs share decision days."""
    n_days, n_assets = price_array.shape
    cash = float(INITIAL_CAPITAL)
    stocks = np.zeros(n_assets, dtype=np.float64)
    daily_values: list[float] = [cash]
    trade_count = 0
    turnover = 0.0
    steps_in_market = 0
    consensus_track: list[str] = []

    # Index decision days into a dict for lookup
    mom_dict = dict(mom_sigs)
    v1_dict = dict(v1_sigs)
    decision_days = sorted(set(mom_dict.keys()) | set(v1_dict.keys()))

    t = 0
    for next_t in decision_days:
        # Advance daily bars from t+1..next_t WITHOUT rebalancing first.
        # (Holding from the previous decision.)
        while t < next_t:
            t += 1
            price = price_array[t]
            equity = float(cash + (stocks * price).sum())
            daily_values.append(equity)
            if float((stocks * price).sum()) > 1e-9:
                steps_in_market += 1

        # Now at decision bar; compute consensus and rebalance.
        m = mom_dict.get(t, "cash")
        v = v1_dict.get(t, "cash")
        decision = _consensus_decision(m, v, mode)
        consensus_track.append(decision)

        target_w = np.zeros(n_assets, dtype=np.float64)
        if decision == "BTC":
            target_w[0] = 1.0
        elif decision == "ETH":
            target_w[1] = 1.0
        # else cash → all zeros

        price = price_array[t]
        pre_equity = float(cash + (stocks * price).sum())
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
                max_buy_dollars = cash / (1 + BUY_COST)
                buy_dollars = min(float(delta[i]), max_buy_dollars)
                if buy_dollars <= 0:
                    continue
                buy_qty = buy_dollars / price[i]
                stocks[i] += buy_qty
                cash -= buy_dollars * (1 + BUY_COST)

        delta_notional = np.abs((stocks - pre_stocks) * price)
        turnover += float(delta_notional.sum())
        if pre_equity > 0 and float(delta_notional.max()) > TRADE_THRESHOLD * pre_equity:
            trade_count += 1

        # The daily_values entry for this bar already exists (loop above), but
        # we want to reflect the *post-rebalance* equity since the rebalance
        # ate fees. Overwrite the last entry.
        daily_values[-1] = float(cash + (stocks * price).sum())

    total_decision_days = max(1, len(daily_values) - 1)
    return {
        "values": daily_values,
        "consensus_track": consensus_track,
        "trades": int(trade_count),
        "turnover": float(turnover),
        "time_in_market": float(steps_in_market / total_decision_days),
    }


# ----- metrics & run paths -----------------------------------------------

def _max_drawdown(values):
    arr = np.asarray(values, dtype=np.float64)
    peak = np.maximum.accumulate(arr)
    return float(((peak - arr) / peak).max() * 100)


def _curve_metrics(values):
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


def _print_one(res, header, bh_return=None):
    print(header)
    if "btc_final" in res:
        print(f"  BTC stack:      {res['btc_final']:.4f}  (1.0 = HODL BTC,  CAGR {res['btc_cagr']:+.2f}%)")
        print(f"  BTC MaxDD:      {res['btc_max_drawdown']:.2f}%")
    print(f"  Return (USD):   {res['total_return']:+.2f}%")
    if bh_return is not None:
        print(f"  Buy & hold BTC: {bh_return:+.2f}%")
    print(f"  Sharpe:         {res['sharpe']:.2f}")
    print(f"  Max drawdown:   {res['max_drawdown']:.2f}%")
    print(f"  Final:          ${res['final']:,.0f}")
    print(f"  Trades:         {res['trades']}")
    print(f"  Turnover:       ${res['turnover']:,.0f}")
    print(f"  Time in market: {res['time_in_market'] * 100:.1f}%")


def _run_single(args, exp_id: str) -> dict:
    df = load_data()
    train_df, test_df = split_data(df)
    train_price, train_tech = df_to_arrays(train_df, INDICATORS)
    test_price, test_tech = df_to_arrays(test_df, INDICATORS)
    train_tech_max = np.max(np.abs(train_tech), axis=0)
    tech_scale = np.where(train_tech_max > 1e-6, train_tech_max, 1.0)
    bh_return = (test_price[-1, 0] / test_price[0, 0] - 1) * 100

    # Momentum signals on test (with lookback warmup from train).
    full_price = np.vstack([train_price, test_price])
    warmup = args.mom_lookback
    mom_segment = full_price[-(len(test_price) + warmup):]
    # Align momentum cadence with v1's: v1's first decision lands at test
    # index 1, so the first segment decision should be at index warmup. We
    # achieve that by starting the cycle at t = warmup - 1 (the loop then
    # increments to warmup, lands the first decision there, and proceeds in
    # 7-day steps from that anchor).
    mom_sigs_all = momentum_signals(mom_segment, args.mom_lookback, args.mom_freq,
                                    initial_offset=warmup)
    # Offset back so day indices reference test_price positions, not the
    # warmup-extended segment.
    mom_sigs = [(t - warmup, sig) for t, sig in mom_sigs_all if t - warmup >= 0]

    # v1 signals on test.
    v1_dir = run_dir("finrl_v1", exp=args.v1_exp, seed=args.v1_seed)
    model_path = v1_dir / "ppo_btc_eth"
    if not model_path.with_suffix(".zip").exists():
        raise SystemExit(f"v1 model not found at {model_path}.zip — train it first.")
    model = PPO.load(str(model_path))
    v1_sigs = v1_signals(test_price, test_tech, tech_scale, model, args.v1_freq)

    sim = simulate_consensus(test_price, mom_sigs, v1_sigs, args.v1_freq, mode=args.mode)
    values = sim["values"]
    btc_prices_for_curve = test_price[:, 0][: len(values)]
    btc_curve = btc_eq_curve(values, btc_prices_for_curve)

    res = _curve_metrics(values)
    res.update(btc_metrics(values, btc_prices_for_curve))
    res.update({
        "version": VERSION, "exp": exp_id, "seed": 0,
        "trades": sim["trades"], "turnover": sim["turnover"],
        "time_in_market": sim["time_in_market"],
        "values": values,
        "consensus_track": sim["consensus_track"],
        "btc_prices": btc_prices_for_curve.tolist(),
        "btc_values": btc_curve.tolist(),
    })

    out_dir = run_dir(VERSION, exp=exp_id, seed=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    _print_one(res, header=f"[consensus] exp={exp_id}  v1={args.v1_exp}/seed={args.v1_seed}"
                          f"  mom=L{args.mom_lookback}F{args.mom_freq}", bh_return=bh_return)
    save_results(out_dir / "results.json", res)

    # Quick chart.
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sim["values"], label="Consensus (v1 ∩ Mom L=90)", linewidth=1.5)
    bh = [sim["values"][0] * test_price[i, 0] / test_price[0, 0] for i in range(len(test_price))]
    ax.plot(bh, label="Buy & Hold BTC", linewidth=1.5, linestyle="--")
    ax.axhline(y=sim["values"][0], color="gray", linestyle=":", alpha=0.5)
    ax.set_title(f"Consensus rule — v1 N={args.v1_freq} ∩ Mom L={args.mom_lookback} F={args.mom_freq}")
    ax.set_xlabel("Trading Day"); ax.set_ylabel("Portfolio Value ($)")
    ax.legend(); fig.tight_layout()
    fig.savefig(str(out_dir / "backtest.png"), dpi=150); plt.close(fig)
    print(f"  Chart:          {out_dir / 'backtest.png'}")
    print(f"  Results:        {out_dir / 'results.json'}")
    return res


def _run_walkforward(args, exp_id: str) -> dict:
    df = load_data()
    chained: list[float] = [INITIAL_CAPITAL]
    chained_btc: list[float] = [1.0]
    last_capital = float(INITIAL_CAPITAL)
    last_btc_stack = 1.0
    per_window: list[dict] = []

    for w, (tr, te) in enumerate(iter_windows(df)):
        # tech_scale from this window's training segment
        _, train_tech = df_to_arrays(tr, INDICATORS)
        test_price, test_tech = df_to_arrays(te, INDICATORS)
        train_tech_max = np.max(np.abs(train_tech), axis=0)
        tech_scale = np.where(train_tech_max > 1e-6, train_tech_max, 1.0)

        v1_dir = run_dir("finrl_v1", exp=args.v1_wf_exp, window=w, seed=args.v1_seed)
        model_path = v1_dir / "ppo_btc_eth"
        if not model_path.with_suffix(".zip").exists():
            print(f"  [warn] window {w} v1 model missing at {model_path}.zip — skipping")
            continue

        train_price, _ = df_to_arrays(tr, INDICATORS)
        full_price = np.vstack([train_price, test_price])
        warmup = args.mom_lookback
        mom_segment = full_price[-(len(test_price) + warmup):]
        mom_sigs_all = momentum_signals(mom_segment, args.mom_lookback, args.mom_freq,
                                        initial_offset=warmup)
        mom_sigs = [(t - warmup, sig) for t, sig in mom_sigs_all if t - warmup >= 0]

        model = PPO.load(str(model_path))
        v1_sigs = v1_signals(test_price, test_tech, tech_scale, model, args.v1_freq)
        sim = simulate_consensus(test_price, mom_sigs, v1_sigs, args.v1_freq, mode=args.mode)

        curve = np.asarray(sim["values"], dtype=np.float64)
        scale = last_capital / curve[0]
        scaled = curve * scale
        chained.extend(scaled[1:].tolist())
        last_capital = float(scaled[-1])

        window_btc_prices = test_price[:, 0][: len(curve)]
        window_btc_curve = btc_eq_curve(curve, window_btc_prices)
        scaled_btc = window_btc_curve * (last_btc_stack / window_btc_curve[0])
        chained_btc.extend(scaled_btc[1:].tolist())
        last_btc_stack = float(scaled_btc[-1])

        per_window.append({"window": w, "trades": sim["trades"],
                           "turnover": sim["turnover"],
                           "time_in_market": sim["time_in_market"]})

    if not per_window:
        raise SystemExit("No walk-forward windows produced — train the v1 wf models first.")

    metrics = _curve_metrics(chained)
    chained_btc_arr = np.asarray(chained_btc, dtype=np.float64)
    agg = {
        "version": VERSION, "exp": exp_id, "seed": 0,
        "walkforward": True, "n_windows": len(per_window),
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
    out_dir = run_dir(VERSION, exp=exp_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg_path = out_dir / "walkforward_seed_0.json"
    save_results(agg_path, agg)
    _print_one(agg, header=f"[consensus] walk-forward exp={exp_id} ({len(per_window)} windows)")
    print(f"  Aggregate:      {agg_path}")
    return agg


def main():
    args = parse_args()
    suffix = "" if args.mode == "strict" else f"-{args.mode}"
    exp_id = args.exp or f"consensus{suffix}-v1N{args.v1_freq}-momL{args.mom_lookback}F{args.mom_freq}"
    if args.walkforward:
        _run_walkforward(args, exp_id)
    else:
        _run_single(args, exp_id)


if __name__ == "__main__":
    main()
