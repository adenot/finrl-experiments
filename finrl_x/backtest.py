"""Backtest the FinRL-X-style PPO/SAC/RecurrentPPO weight-allocator on the test set."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC
from sb3_contrib import RecurrentPPO, QRDQN

from finrl_x.env_weight import WeightCryptoEnv
from finrl_x.train import model_filename
from shared.btc_metrics import btc_eq_curve, btc_max_drawdown, btc_cagr, btc_metrics, btc_prices_from_price_array
from shared.data_utils import (
    load_data, df_to_arrays, split_data, btc_column_index, get_indicators,
)
from shared.runs import run_dir, save_results
from shared.walkforward import iter_windows

VERSION = "finrl_x"
INITIAL_CAPITAL = 1_000_000
ALGO_CLASSES = {"ppo": PPO, "sac": SAC, "qrdqn": QRDQN}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp", type=str, default=None)
    p.add_argument("--decision-freq", type=int, default=1,
                   help="Must match the value used at training time.")
    p.add_argument("--algo", choices=list(ALGO_CLASSES.keys()), default="ppo",
                   help="Must match the value used at training time.")
    p.add_argument("--discrete", action="store_true",
                   help="E.4 — match --discrete used at training time.")
    p.add_argument("--no-cash", action="store_true",
                   help="E.24c — match --no-cash used at training time (Discrete(N), no cash).")
    p.add_argument("--expanding", action="store_true",
                   help="E.27 — match --expanding used at training time (same test schedule).")
    p.add_argument("--train-years", type=int, default=2,
                   help="Match the value used at training time.")
    p.add_argument("--data-path", type=str, default=None,
                   help="E.10 — override default dataset CSV path.")
    p.add_argument("--recurrent", action="store_true",
                   help="E.13/E.14 — load RecurrentPPO model (must match training). "
                        "Looks for 'recurrent_ppo.zip' instead of 'ppo_btc_eth.zip'.")
    p.add_argument("--walkforward", action="store_true")
    return p.parse_args()


def _max_drawdown(values):
    peak = values[0]
    max_dd = 0
    for v in values:
        if v > peak:
            peak = v
        dd = (peak - v) / peak * 100
        if dd > max_dd:
            max_dd = dd
    return max_dd


def _curve_metrics(values: list[float] | np.ndarray) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    total_return = (arr[-1] / arr[0] - 1) * 100
    daily = np.diff(arr) / arr[:-1]
    sharpe = float((daily.mean() / daily.std()) * np.sqrt(365)) if daily.std() > 0 else 0.0
    return {
        "total_return": float(total_return),
        "sharpe": sharpe,
        "max_drawdown": float(_max_drawdown(arr.tolist())),
        "final": float(arr[-1]),
    }


def _backtest_one_window(train_df: pd.DataFrame, test_df: pd.DataFrame,
                         out_dir: Path, seed: int,
                         decision_freq: int = 1, algo: str = "ppo",
                         discrete: bool = False,
                         recurrent: bool = False,
                         btc_index: int = 0,
                         no_cash: bool = False) -> dict:
    inds = get_indicators(train_df)
    _, train_tech = df_to_arrays(train_df, inds)
    test_price, test_tech = df_to_arrays(test_df, inds)
    train_tech_max = np.max(np.abs(train_tech), axis=0)
    tech_scale = np.where(train_tech_max > 1e-6, train_tech_max, 1.0)

    test_env = WeightCryptoEnv(
        config={"price_array": test_price, "tech_array": test_tech,
                "tech_scale": tech_scale, "btc_index": btc_index},
        lookback=1, initial_capital=INITIAL_CAPITAL,
        buy_cost_pct=0.001, sell_cost_pct=0.001,
        decision_freq=decision_freq,
        discrete=discrete,
        no_cash=no_cash,
    )

    fname = model_filename(algo, recurrent)
    if recurrent:
        model = RecurrentPPO.load(str(out_dir / fname))
    else:
        model_cls = ALGO_CLASSES[algo]
        model = model_cls.load(str(out_dir / fname))
    state, _ = test_env.reset(seed=seed)
    target_weights = []

    # RecurrentPPO carries an LSTM hidden state across timesteps within an
    # episode. episode_starts must be True only on the first step of an
    # episode; we have one episode per window here.
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool) if recurrent else None

    done = False
    while not done:
        if recurrent:
            action, lstm_states = model.predict(
                state, state=lstm_states, episode_start=episode_starts,
                deterministic=True,
            )
            episode_starts = np.zeros((1,), dtype=bool)
        else:
            action, _ = model.predict(state, deterministic=True)
        target_weights.append(float(test_env._action_to_weights(action)[0]))
        state, _, done, _, _ = test_env.step(action)

    # Daily-resolution equity trail (one entry per underlying bar) so the
    # curve and Sharpe stay comparable across decision_freq values.
    portfolio_values = list(map(float, test_env.daily_values))

    btc_prices = btc_prices_from_price_array(test_price, test_env.btc_index)
    btc_prices_aligned = btc_prices[test_env.lookback - 1 : test_env.lookback - 1 + len(portfolio_values)]
    btc_curve = btc_eq_curve(portfolio_values, btc_prices_aligned)

    res = _curve_metrics(portfolio_values)
    res.update(btc_metrics(portfolio_values, btc_prices_aligned))
    res.update({
        "version": VERSION,
        "seed": seed,
        "decision_freq": int(decision_freq),
        "trades": int(test_env.trade_count),
        "turnover": float(test_env.turnover),
        "time_in_market": float(test_env.time_in_market),
        "values": portfolio_values,
        "target_weights": target_weights,
        "btc_prices": btc_prices_aligned.tolist(),
        "btc_values": btc_curve.tolist(),
    })
    return res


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


def _plot_single(values, target_weights, test_price, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(values, label="FinRL-X (weight)", linewidth=1.5)
    bh = [values[0] * test_price[i, 0] / test_price[0, 0] for i in range(len(test_price))]
    axes[0].plot(bh, label="Buy & Hold", linewidth=1.5, linestyle="--")
    axes[0].axhline(y=values[0], color="gray", linestyle=":", alpha=0.5)
    axes[0].set_title("FinRL-X (weight-centric) — PPO vs Buy & Hold — BTC/ETH")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend()
    # When decision_freq > 1 the policy emits one weight per macro-step but
    # the equity curve is daily — repeat each weight to keep the x-axes
    # aligned (a "stairstep" target_weight track).
    n_days = max(len(values) - 1, 1)
    if target_weights:
        repeats = max(1, n_days // len(target_weights))
        tw_daily = np.repeat(np.asarray(target_weights), repeats)
        # Pad the tail to match if integer division left it short.
        if len(tw_daily) < n_days:
            tw_daily = np.concatenate([tw_daily,
                                       np.full(n_days - len(tw_daily), tw_daily[-1])])
        tw_daily = tw_daily[:n_days]
    else:
        tw_daily = np.zeros(n_days)
    axes[1].plot(tw_daily, color="tab:orange", linewidth=1)
    axes[1].set_ylabel("BTC/ETH target weight")
    axes[1].set_xlabel("Trading Day")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def _backtest_single(seed: int, exp: str | None, decision_freq: int = 1,
                     algo: str = "ppo", discrete: bool = False,
                     recurrent: bool = False, no_cash: bool = False) -> dict:
    df = load_data()
    btc_index = btc_column_index(df)
    train_df, test_df = split_data(df)
    test_price, _ = df_to_arrays(test_df, get_indicators(test_df))
    bh_return = (test_price[-1, btc_index] / test_price[0, btc_index] - 1) * 100

    out_dir = run_dir(VERSION, exp=exp, seed=seed if exp else None)
    res = _backtest_one_window(train_df, test_df, out_dir, seed,
                               decision_freq=decision_freq, algo=algo,
                               discrete=discrete, recurrent=recurrent,
                               btc_index=btc_index, no_cash=no_cash)
    res["exp"] = exp
    res["algo"] = algo

    _print_one(res, header=f"[FinRL-X] exp={exp} seed={seed} algo={algo} freq={decision_freq}",
               bh_return=bh_return)
    chart_path = out_dir / "backtest.png"
    _plot_single(res["values"], res["target_weights"], test_price, chart_path)
    print(f"  Chart:          {chart_path}")

    if exp is not None:
        save_results(out_dir / "results.json", res)
        print(f"  Results:        {out_dir / 'results.json'}")
    return res


def _backtest_walkforward(seed: int, exp: str, decision_freq: int = 1,
                          algo: str = "ppo", discrete: bool = False,
                          train_years: int = 2,
                          data_path: str | None = None,
                          recurrent: bool = False,
                          no_cash: bool = False,
                          expanding: bool = False) -> dict:
    df = load_data(data_path) if data_path else load_data()
    btc_index = btc_column_index(df)
    per_window: list[dict] = []
    chained_curve: list[float] = [INITIAL_CAPITAL]
    chained_btc: list[float] = [1.0]
    last_capital = float(INITIAL_CAPITAL)
    last_btc_stack = 1.0
    fname = model_filename(algo, recurrent)

    for w, (tr, te) in enumerate(iter_windows(df, train_years=train_years,
                                              expanding=expanding)):
        out_dir = run_dir(VERSION, exp=exp, window=w, seed=seed)
        if not (out_dir / f"{fname}.zip").exists():
            print(f"  [warn] window {w} model missing at {out_dir} — skipping window")
            continue
        res = _backtest_one_window(tr, te, out_dir, seed,
                                   decision_freq=decision_freq, algo=algo,
                                   discrete=discrete, recurrent=recurrent,
                                   btc_index=btc_index, no_cash=no_cash)
        res["window"] = w
        save_results(out_dir / "results.json", res)
        per_window.append(res)

        curve = np.asarray(res["values"], dtype=np.float64)
        scaled = curve * (last_capital / curve[0])
        chained_curve.extend(scaled[1:].tolist())
        last_capital = float(scaled[-1])

        btc_curve = np.asarray(res["btc_values"], dtype=np.float64)
        scaled_btc = btc_curve * (last_btc_stack / btc_curve[0])
        chained_btc.extend(scaled_btc[1:].tolist())
        last_btc_stack = float(scaled_btc[-1])

    if not per_window:
        raise SystemExit("No walk-forward window models found — train first with --walkforward.")

    chained_metrics = _curve_metrics(chained_curve)
    chained_btc_arr = np.asarray(chained_btc, dtype=np.float64)
    agg = {
        "version": VERSION,
        "exp": exp,
        "seed": seed,
        "decision_freq": int(decision_freq),
        "walkforward": True,
        "n_windows": len(per_window),
        "trades": int(sum(r["trades"] for r in per_window)),
        "turnover": float(sum(r["turnover"] for r in per_window)),
        "time_in_market": float(np.mean([r["time_in_market"] for r in per_window])),
        "values": chained_curve,
        "btc_values": chained_btc,
        "btc_final": float(chained_btc_arr[-1]),
        "btc_max_drawdown": btc_max_drawdown(chained_btc_arr),
        "btc_cagr": btc_cagr(chained_btc_arr),
        **chained_metrics,
    }
    agg_path = run_dir(VERSION, exp=exp) / f"walkforward_seed_{seed}.json"
    save_results(agg_path, agg)

    _print_one(agg, header=f"[FinRL-X] walk-forward exp={exp} seed={seed} ({len(per_window)} windows)")
    print(f"  Aggregate:      {agg_path}")
    return agg


def backtest(seed: int = 0, exp: str | None = None, walkforward: bool = False,
             decision_freq: int = 1, algo: str = "ppo",
             discrete: bool = False, train_years: int = 2,
             data_path: str | None = None,
             recurrent: bool = False, no_cash: bool = False,
             expanding: bool = False) -> dict:
    if walkforward:
        if exp is None:
            raise SystemExit("--walkforward requires --exp")
        return _backtest_walkforward(seed, exp, decision_freq=decision_freq, algo=algo,
                                     discrete=discrete, train_years=train_years,
                                     data_path=data_path, recurrent=recurrent,
                                     no_cash=no_cash, expanding=expanding)
    return _backtest_single(seed, exp, decision_freq=decision_freq, algo=algo,
                            discrete=discrete, recurrent=recurrent, no_cash=no_cash)


def main():
    args = parse_args()
    backtest(seed=args.seed, exp=args.exp, walkforward=args.walkforward,
             decision_freq=args.decision_freq, algo=args.algo,
             discrete=args.discrete, train_years=args.train_years,
             data_path=args.data_path, recurrent=args.recurrent,
             no_cash=args.no_cash, expanding=args.expanding)


if __name__ == "__main__":
    main()
