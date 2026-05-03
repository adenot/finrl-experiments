"""Side-by-side comparison: FinRL v1 (units) vs FinRL-X (weight) on BTC/ETH test set."""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from finrl_v1.env_crypto import CryptoEnv
from finrl_x.env_weight import WeightCryptoEnv


INITIAL_CAPITAL = 1_000_000
BUY_COST = 0.001
SELL_COST = 0.001


def run_episode(env, model):
    state, _ = env.reset()
    values = [env.initial_cash if hasattr(env, "initial_cash") else env.initial_total_asset]
    done = False
    while not done:
        action, _ = model.predict(state, deterministic=True)
        state, _, done, _, _ = env.step(action)
        values.append(env.total_asset)
    return np.array(values), {
        "trades": int(getattr(env, "trade_count", 0)),
        "turnover": float(getattr(env, "turnover", 0.0)),
        "time_in_market": float(getattr(env, "time_in_market", 0.0)),
    }


def metrics(values: np.ndarray, label: str, trade_stats: dict | None = None) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    total_return = (arr[-1] / arr[0] - 1) * 100
    daily = np.diff(arr) / arr[:-1]
    if daily.std() > 0:
        sharpe = (daily.mean() / daily.std()) * np.sqrt(365)  # crypto trades 365 days
    else:
        sharpe = 0.0
    peak = np.maximum.accumulate(arr)
    max_dd = ((peak - arr) / peak).max() * 100
    stats = trade_stats or {}
    return {
        "label": label,
        "total_return": total_return,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "final": arr[-1],
        "values": arr,
        "trades": int(stats.get("trades", 0)),
        "turnover": float(stats.get("turnover", 0.0)),
        "time_in_market": float(stats.get("time_in_market", 0.0)),
    }


def main():
    df = load_data()
    train_df, test_df = split_data(df)
    train_price, train_tech = df_to_arrays(train_df, INDICATORS)
    test_price, test_tech = df_to_arrays(test_df, INDICATORS)

    train_tech_max = np.max(np.abs(train_tech), axis=0)
    tech_scale = np.where(train_tech_max > 1e-6, train_tech_max, 1.0)

    common_cfg = dict(
        price_array=test_price,
        tech_array=test_tech,
        tech_scale=tech_scale,
    )

    v1_env = CryptoEnv(
        config=common_cfg, lookback=1, initial_capital=INITIAL_CAPITAL,
        buy_cost_pct=BUY_COST, sell_cost_pct=SELL_COST,
    )
    v2_env = WeightCryptoEnv(
        config=common_cfg, lookback=1, initial_capital=INITIAL_CAPITAL,
        buy_cost_pct=BUY_COST, sell_cost_pct=SELL_COST,
    )

    v1_model = PPO.load("trained_models/finrl_v1/ppo_btc_eth")
    v2_model = PPO.load("trained_models/finrl_x/ppo_btc_eth")

    v1_vals, v1_stats = run_episode(v1_env, v1_model)
    v2_vals, v2_stats = run_episode(v2_env, v2_model)
    bh_vals = np.array(
        [INITIAL_CAPITAL * test_price[i, 0] / test_price[0, 0]
         for i in range(len(test_price))]
    )
    # Buy & Hold: one initial allocation, fully invested forever.
    bh_stats = {
        "trades": 1,
        "turnover": float(INITIAL_CAPITAL),
        "time_in_market": 1.0,
    }

    rows = [
        metrics(v1_vals, "FinRL v1 (units-action)", v1_stats),
        metrics(v2_vals, "FinRL-X (weight-action)", v2_stats),
        metrics(bh_vals, "Buy & Hold", bh_stats),
    ]

    print()
    header = (f"{'Strategy':<26}{'Return':>10}{'Sharpe':>10}{'MaxDD':>10}"
              f"{'Final $':>16}{'Trades':>9}{'Turnover':>14}{'TimeInMkt':>11}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['label']:<26}"
              f"{r['total_return']:>+9.2f}%"
              f"{r['sharpe']:>10.2f}"
              f"{r['max_dd']:>9.2f}%"
              f"{r['final']:>16,.0f}"
              f"{r['trades']:>9d}"
              f"{r['turnover']:>13,.0f}$"
              f"{r['time_in_market'] * 100:>10.1f}%")

    fig, ax = plt.subplots(figsize=(12, 6))
    for r in rows:
        ls = "--" if r["label"] == "Buy & Hold" else "-"
        ax.plot(r["values"], label=r["label"], linewidth=1.5, linestyle=ls)
    ax.set_xlabel("Trading day (test set)")
    ax.set_ylabel("Portfolio Value ($)")
    ax.set_title("BTC/ETH — FinRL v1 vs FinRL-X-style vs Buy & Hold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = "trained_models/comparison.png"
    fig.savefig(out, dpi=150)
    print(f"\nChart saved: {out}")


if __name__ == "__main__":
    main()
