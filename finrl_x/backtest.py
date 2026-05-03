"""Backtest the FinRL-X-style PPO weight-allocator on the test set."""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from finrl_x.env_weight import WeightCryptoEnv
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from shared.runs import run_dir, save_results

VERSION = "finrl_x"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp", type=str, default=None)
    return p.parse_args()


def backtest(seed: int = 0, exp: str | None = None) -> dict:
    df = load_data()
    train_df, test_df = split_data(df)
    test_price, test_tech = df_to_arrays(test_df, INDICATORS)

    _, train_tech = df_to_arrays(train_df, INDICATORS)
    train_tech_max = np.max(np.abs(train_tech), axis=0)
    tech_scale = np.where(train_tech_max > 1e-6, train_tech_max, 1.0)

    test_env = WeightCryptoEnv(
        config={
            "price_array": test_price,
            "tech_array": test_tech,
            "tech_scale": tech_scale,
        },
        lookback=1,
        initial_capital=1_000_000,
        buy_cost_pct=0.001,
        sell_cost_pct=0.001,
    )

    out_dir = run_dir(VERSION, exp=exp, seed=seed if exp else None)
    model = PPO.load(str(out_dir / "ppo_btc_eth"))

    state, _ = test_env.reset(seed=seed)
    portfolio_values = [test_env.initial_cash]
    target_weights = []

    done = False
    while not done:
        action, _ = model.predict(state, deterministic=True)
        target_weights.append(test_env._action_to_weights(action)[0])
        state, _, done, _, _ = test_env.step(action)
        portfolio_values.append(test_env.total_asset)

    total_return = (portfolio_values[-1] / portfolio_values[0] - 1) * 100
    max_drawdown = _max_drawdown(portfolio_values)
    bh_return = (test_price[-1, 0] / test_price[0, 0] - 1) * 100

    arr = np.asarray(portfolio_values, dtype=np.float64)
    daily = np.diff(arr) / arr[:-1]
    sharpe = float((daily.mean() / daily.std()) * np.sqrt(365)) if daily.std() > 0 else 0.0

    print(f"[FinRL-X] PPO return:    {total_return:+.2f}%")
    print(f"Buy & hold return:       {bh_return:+.2f}%")
    print(f"Sharpe:                  {sharpe:.2f}")
    print(f"Max drawdown:            {max_drawdown:.2f}%")
    print(f"Final portfolio:         ${portfolio_values[-1]:,.0f}")
    print(f"Trades:                  {test_env.trade_count}")
    print(f"Turnover:                ${test_env.turnover:,.0f}")
    print(f"Time in market:          {test_env.time_in_market * 100:.1f}%")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    days = range(len(portfolio_values))
    axes[0].plot(days, portfolio_values, label="FinRL-X (weight)", linewidth=1.5)
    bh = [portfolio_values[0] * test_price[i, 0] / test_price[0, 0]
          for i in range(len(test_price))]
    axes[0].plot(range(len(bh)), bh, label="Buy & Hold", linewidth=1.5, linestyle="--")
    axes[0].axhline(y=portfolio_values[0], color="gray", linestyle=":", alpha=0.5)
    axes[0].set_title("FinRL-X (weight-centric) — PPO vs Buy & Hold — BTC/ETH")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend()

    axes[1].plot(target_weights, color="tab:orange", linewidth=1)
    axes[1].set_ylabel("BTC/ETH target weight")
    axes[1].set_xlabel("Trading Day")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    chart_path = out_dir / "backtest.png"
    fig.savefig(str(chart_path), dpi=150)
    plt.close(fig)
    print(f"Chart saved: {chart_path}")

    results = {
        "version": VERSION,
        "exp": exp,
        "seed": seed,
        "total_return": float(total_return),
        "sharpe": sharpe,
        "max_drawdown": float(max_drawdown),
        "final": float(portfolio_values[-1]),
        "trades": int(test_env.trade_count),
        "turnover": float(test_env.turnover),
        "time_in_market": float(test_env.time_in_market),
        "values": list(map(float, portfolio_values)),
        "target_weights": list(map(float, target_weights)),
    }
    if exp is not None:
        save_results(out_dir / "results.json", results)
        print(f"Results saved: {out_dir / 'results.json'}")
    return results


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


def main():
    args = parse_args()
    backtest(seed=args.seed, exp=args.exp)


if __name__ == "__main__":
    main()
