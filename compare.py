"""Side-by-side comparison: FinRL v1 (units) vs FinRL-X (weight) on BTC/ETH test set.

Two modes:
  - default: load the baseline trained_models/<version>/ppo_btc_eth.zip and
    print a single-row table per strategy.
  - --aggregate --exp <id>: scan all seeds under each version's exp_<id>/,
    aggregate metrics (mean ± std), and plot equity-curve mean ± 1σ band.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from shared.btc_metrics import btc_metrics
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from shared.runs import list_seed_dirs, load_results, run_dir
from finrl_v1.env_crypto import CryptoEnv
from finrl_x.env_weight import WeightCryptoEnv


INITIAL_CAPITAL = 1_000_000
BUY_COST = 0.001
SELL_COST = 0.001

SCALAR_KEYS = ("btc_final", "btc_max_drawdown", "btc_cagr",
               "total_return", "sharpe", "max_drawdown", "final",
               "trades", "turnover", "time_in_market")

# Promoted experiments — see ROADMAP. Each entry is rendered as an extra
# row in `python -m compare` against the same test split. Single-seed
# row; for multi-seed mean ± σ, use `python -m compare --aggregate --exp <id>`.
# Tuple shape: (label, version, exp_id, seed, decision_freq).
PROMOTED = [
    ("v1 N=7 (2.4)",  "finrl_v1", "2.4-N7", 0, 7),
    ("FinRL-X N=3 (2.4)", "finrl_x",  "2.4-N3", 0, 3),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=str, default=None,
                   help="Experiment id. Required with --aggregate or --walkforward.")
    p.add_argument("--aggregate", action="store_true",
                   help="Aggregate over all seeds under exp_<id> for each version.")
    p.add_argument("--walkforward", action="store_true",
                   help="Aggregate over the chained walk-forward OOS curves "
                        "(per-seed walkforward_seed_<N>.json) instead of the "
                        "single-split per-seed results.json.")
    return p.parse_args()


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


def metrics(values: np.ndarray, label: str, trade_stats: dict | None = None,
            btc_prices: np.ndarray | None = None) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    total_return = (arr[-1] / arr[0] - 1) * 100
    daily = np.diff(arr) / arr[:-1]
    if daily.std() > 0:
        sharpe = (daily.mean() / daily.std()) * np.sqrt(365)
    else:
        sharpe = 0.0
    peak = np.maximum.accumulate(arr)
    max_dd = ((peak - arr) / peak).max() * 100
    stats = trade_stats or {}
    out = {
        "label": label,
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "final": arr[-1],
        "values": arr,
        "trades": int(stats.get("trades", 0)),
        "turnover": float(stats.get("turnover", 0.0)),
        "time_in_market": float(stats.get("time_in_market", 0.0)),
    }
    if btc_prices is not None:
        # Align lengths: equity trail and BTC price series can differ by one
        # bar (env's initial value vs first traded bar). Take the shared head.
        n = min(len(arr), len(btc_prices))
        out.update(btc_metrics(arr[:n], np.asarray(btc_prices)[:n]))
    return out


def _print_baseline_table(rows):
    print()
    header = (f"{'Strategy':<26}{'BTC':>9}{'BTC-DD':>10}{'Return':>10}{'Sharpe':>10}"
              f"{'MaxDD':>10}{'Final $':>16}{'Trades':>9}{'Turnover':>14}{'TimeInMkt':>11}")
    print(header)
    print("-" * len(header))
    for r in rows:
        btc_final = r.get('btc_final')
        btc_dd = r.get('btc_max_drawdown')
        btc_str = f"{btc_final:>9.4f}" if btc_final is not None else f"{'—':>9}"
        btc_dd_str = f"{btc_dd:>9.2f}%" if btc_dd is not None else f"{'—':>10}"
        print(f"{r['label']:<26}"
              f"{btc_str}"
              f"{btc_dd_str}"
              f"{r['total_return']:>+9.2f}%"
              f"{r['sharpe']:>10.2f}"
              f"{r['max_drawdown']:>9.2f}%"
              f"{r['final']:>16,.0f}"
              f"{r['trades']:>9d}"
              f"{r['turnover']:>13,.0f}$"
              f"{r['time_in_market'] * 100:>10.1f}%")


def _baseline_main():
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
    bh_stats = {"trades": 1, "turnover": float(INITIAL_CAPITAL), "time_in_market": 1.0}

    btc_prices_series = test_price[:, 0]

    rows = [
        metrics(v1_vals, "FinRL v1 (units-action)", v1_stats, btc_prices=btc_prices_series),
        metrics(v2_vals, "FinRL-X (weight-action)", v2_stats, btc_prices=btc_prices_series),
        metrics(bh_vals, "Buy & Hold BTC", bh_stats, btc_prices=btc_prices_series),
    ]

    # Promoted experiments — single-seed snapshot for the baseline table.
    for label, ver, exp_id, seed, freq in PROMOTED:
        model_path = run_dir(ver, exp=exp_id, seed=seed) / "ppo_btc_eth"
        if not model_path.with_suffix(".zip").exists():
            print(f"  [warn] {label}: model not on disk at {model_path}.zip — skipping")
            continue
        env_cls = CryptoEnv if ver == "finrl_v1" else WeightCryptoEnv
        env = env_cls(
            config=common_cfg, lookback=1, initial_capital=INITIAL_CAPITAL,
            buy_cost_pct=BUY_COST, sell_cost_pct=SELL_COST,
            decision_freq=freq,
        )
        try:
            model = PPO.load(str(model_path))
            vals, stats = run_episode(env, model)
        except (ValueError, RuntimeError, AssertionError) as exc:
            # Most common cause: model was trained on different num_assets /
            # obs-space shape (e.g. the original single-asset ratio dataset
            # vs the current 2-asset BTC+ETH dataset).
            print(f"  [warn] {label}: cannot load on this dataset ({type(exc).__name__}: {exc}) — skipping")
            continue
        # Use the env's daily trail so Sharpe/MaxDD stay daily-resolution.
        vals = np.asarray(env.daily_values, dtype=np.float64)
        rows.append(metrics(vals, label, stats, btc_prices=btc_prices_series))

    _print_baseline_table(rows)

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


def _gather_seed_results(version: str, exp: str) -> list[dict]:
    out = []
    for seed_dir in list_seed_dirs(version, exp):
        rj = seed_dir / "results.json"
        if not rj.exists():
            print(f"  [warn] {rj} missing — skipping {seed_dir.name}")
            continue
        out.append(load_results(rj))
    return out


def _gather_walkforward_results(version: str, exp: str) -> list[dict]:
    """Find ``walkforward_seed_<N>.json`` files under exp_<id>/ for one version."""
    parent = run_dir(version, exp=exp)
    if not parent.exists():
        return []
    pairs: list[tuple[int, dict]] = []
    for child in parent.glob("walkforward_seed_*.json"):
        try:
            seed = int(child.stem.split("_")[-1])
        except ValueError:
            continue
        pairs.append((seed, load_results(child)))
    return [r for _, r in sorted(pairs)]


def _print_aggregate_row(label, runs):
    if not runs:
        print(f"{label:<26}  (no results)")
        return
    arrs = {k: np.asarray([r.get(k, float('nan')) for r in runs], dtype=np.float64)
            for k in SCALAR_KEYS}

    def fmt(k, suffix="", scale=1.0, fmt_str="{:+.2f}"):
        m, s = np.nanmean(arrs[k]) * scale, np.nanstd(arrs[k], ddof=0) * scale
        if np.isnan(m):
            return f"{'—':>7}"
        return f"{fmt_str.format(m)}±{fmt_str.format(s).lstrip('+')}{suffix}"

    print(f"{label:<26}  "
          f"BTC={fmt('btc_final', fmt_str='{:.4f}')}  "
          f"BTC-DD={fmt('btc_max_drawdown', suffix='%', fmt_str='{:.2f}')}  "
          f"return={fmt('total_return', suffix='%')}  "
          f"sharpe={fmt('sharpe', fmt_str='{:.2f}')}  "
          f"maxdd={fmt('max_drawdown', suffix='%', fmt_str='{:.2f}')}  "
          f"trades={fmt('trades', fmt_str='{:.1f}')}  "
          f"turnover={fmt('turnover', fmt_str='{:,.0f}')}$  "
          f"tim={fmt('time_in_market', suffix='%', scale=100, fmt_str='{:.1f}')}  "
          f"n={len(runs)}")


def _aggregate_main(exp: str, walkforward: bool = False):
    df = load_data()

    out_root = Path("trained_models")
    out_root.mkdir(parents=True, exist_ok=True)

    mode = "walk-forward OOS" if walkforward else "single-split"
    print(f"\n=== Aggregate over seeds: exp={exp} ({mode}) ===")

    series = {}
    for version, label in [("finrl_v1", "FinRL v1 (units-action)"),
                           ("finrl_x",  "FinRL-X (weight-action)")]:
        if walkforward:
            runs = _gather_walkforward_results(version, exp)
        else:
            runs = _gather_seed_results(version, exp)
        _print_aggregate_row(label, runs)
        if runs:
            curves = [np.asarray(r["values"], dtype=np.float64) for r in runs]
            min_len = min(len(c) for c in curves)
            stack = np.stack([c[:min_len] for c in curves], axis=0)
            series[label] = (stack.mean(axis=0), stack.std(axis=0, ddof=0))

    # Buy & Hold reference, computed against the same time span.
    if walkforward:
        # Concat B&H over each test window, chain-scaled the same way the
        # agent curves were chained, so the visual baseline is comparable.
        from shared.walkforward import iter_windows
        bh_chain: list[float] = [INITIAL_CAPITAL]
        last = float(INITIAL_CAPITAL)
        for _, te in iter_windows(df):
            tp, _ = df_to_arrays(te, INDICATORS)
            curve = np.asarray(
                [last * tp[i, 0] / tp[0, 0] for i in range(len(tp))],
                dtype=np.float64,
            )
            bh_chain.extend(curve[1:].tolist())
            last = float(curve[-1])
        bh = np.asarray(bh_chain, dtype=np.float64)
    else:
        _, test_df = split_data(df)
        test_price, _ = df_to_arrays(test_df, INDICATORS)
        bh = np.array(
            [INITIAL_CAPITAL * test_price[i, 0] / test_price[0, 0]
             for i in range(len(test_price))],
            dtype=np.float64,
        )

    bh_metrics = metrics(bh, "Buy & Hold BTC",
                         {"trades": 1, "turnover": float(INITIAL_CAPITAL), "time_in_market": 1.0})
    # HODL of BTC by definition stays at 1.0 BTC forever — no need to compute.
    print(f"{'Buy & Hold BTC':<26}  "
          f"BTC=1.0000           "
          f"BTC-DD=0.00%           "
          f"return={bh_metrics['total_return']:+.2f}%  "
          f"sharpe={bh_metrics['sharpe']:.2f}  "
          f"maxdd={bh_metrics['max_drawdown']:.2f}%  "
          f"trades=1  "
          f"turnover={INITIAL_CAPITAL:,.0f}$  "
          f"tim=100.0%  n=1")

    fig, ax = plt.subplots(figsize=(12, 6))
    for label, (mean, std) in series.items():
        x = np.arange(len(mean))
        ax.plot(x, mean, label=label, linewidth=1.5)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)
    if series:
        any_mean = next(iter(series.values()))[0]
        bh_truncated = bh[: len(any_mean)]
        ax.plot(np.arange(len(bh_truncated)), bh_truncated,
                label="Buy & Hold", linewidth=1.2, linestyle="--", color="gray")
    ax.set_xlabel("Trading day" + (" (chained OOS)" if walkforward else " (test set)"))
    ax.set_ylabel("Portfolio Value ($)")
    title_suffix = "walk-forward OOS" if walkforward else "single-split"
    ax.set_title(f"BTC/ETH — exp={exp} ({title_suffix}) — mean ± 1σ over seeds")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    suffix = "_walkforward" if walkforward else ""
    out_path = out_root / f"comparison_{exp}{suffix}.png"
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"\nChart saved: {out_path}")


def main():
    args = parse_args()
    if args.aggregate or args.walkforward:
        if args.exp is None:
            raise SystemExit("--aggregate / --walkforward requires --exp")
        _aggregate_main(args.exp, walkforward=args.walkforward)
    else:
        _baseline_main()


if __name__ == "__main__":
    main()
