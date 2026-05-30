"""Ensemble backtest — load top-K trained policies per WF window and combine
their actions via majority vote or probability averaging.

Supports PPO, RecurrentPPO (LSTM), and N-asset discrete envs (Discrete(N+1)
action space: one per asset + cash). Goal: smooth out seed-to-seed noise; the
project's E.14 result (RecurrentPPO + BTC/ETH/SOL/cash + monthly + ensemble of
seeds 16, 7, 0) is the canonical use of this tool.

Usage (E.14 winner)::

    python -m ensemble_backtest \\
        --exp 3.14-recurrent-3asset-wf \\
        --seeds 16,7,0 \\
        --train-years 4 \\
        --data-path data/crypto_btc_eth_sol_processed.csv \\
        --recurrent \\
        --decision-freq 30 \\
        --out-exp 3.14-ensemble-16-7-0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC
from sb3_contrib import RecurrentPPO, QRDQN

from finrl_x.env_weight import WeightCryptoEnv
from finrl_x.train import model_filename
from shared.btc_metrics import (
    btc_eq_curve,
    btc_max_drawdown,
    btc_cagr,
    btc_prices_from_price_array,
)
from shared.data_utils import load_data, df_to_arrays, btc_column_index, get_indicators
from shared.runs import save_results
from shared.walkforward import iter_windows


def majority_vote(actions: list[int], n_actions: int) -> int:
    """Plurality argmax. Ties broken by lowest action index (np.argmax default)."""
    counts = np.bincount(actions, minlength=n_actions)
    return int(np.argmax(counts))


def averaged_probs(models, state: np.ndarray, n_actions: int) -> int:
    """Average the Categorical action distribution across models, then argmax.

    Note: in E.9/E.14 experiments, majority vote outperformed prob averaging
    (probs averaging dilutes confident decisions). Kept for future ablations.
    """
    import torch
    probs_sum = np.zeros(n_actions, dtype=np.float64)
    for m in models:
        obs_tensor, _ = m.policy.obs_to_tensor(state)
        with torch.no_grad():
            dist = m.policy.get_distribution(obs_tensor)
            probs = dist.distribution.probs.cpu().numpy().ravel()
        probs_sum += probs
    return int(np.argmax(probs_sum))


def _load_model(path: Path, recurrent: bool, algo: str = "ppo"):
    if recurrent:
        return RecurrentPPO.load(str(path))
    if algo == "qrdqn":
        return QRDQN.load(str(path))
    if algo == "sac":
        return SAC.load(str(path))
    return PPO.load(str(path))


def ensemble_walkforward(seeds: list[int], exp: str, train_years: int = 4,
                          method: str = "vote",
                          data_path: str | None = None,
                          decision_freq: int = 30,
                          recurrent: bool = False,
                          algo: str = "ppo") -> dict:
    df = load_data(data_path) if data_path else load_data()
    btc_index = btc_column_index(df)
    chained_curve: list[float] = [1_000_000.0]
    chained_btc: list[float] = [1.0]
    last_capital = 1_000_000.0
    last_btc_stack = 1.0
    per_window: list[dict] = []
    fname = model_filename(algo, recurrent)

    for w, (tr, te) in enumerate(iter_windows(df, train_years=train_years)):
        inds = get_indicators(tr)
        _, train_tech = df_to_arrays(tr, inds)
        test_price, test_tech = df_to_arrays(te, inds)
        tmax = np.max(np.abs(train_tech), axis=0)
        tscale = np.where(tmax > 1e-6, tmax, 1.0)

        models = []
        for s in seeds:
            mp = Path(f"trained_models/finrl_x/exp_{exp}/window_{w}/seed_{s}/{fname}.zip")
            if not mp.exists():
                print(f"  [warn] missing window {w} seed {s} at {mp}")
                continue
            models.append(_load_model(mp, recurrent))
        if not models:
            continue

        env = WeightCryptoEnv(
            config={"price_array": test_price, "tech_array": test_tech,
                    "tech_scale": tscale, "btc_index": btc_index},
            lookback=1, initial_capital=1_000_000,
            buy_cost_pct=0.001, sell_cost_pct=0.001,
            decision_freq=decision_freq, discrete=True,
        )
        n_actions = int(env.action_space.n)  # Discrete(N+1): N assets + cash
        state, _ = env.reset(seed=0)
        # Per-model LSTM state (None for non-recurrent).
        lstm_states = [None] * len(models)
        episode_starts = np.ones((1,), dtype=bool) if recurrent else None

        done = False
        while not done:
            if recurrent:
                actions = []
                new_states = []
                for i, m in enumerate(models):
                    a, ls = m.predict(state, state=lstm_states[i],
                                      episode_start=episode_starts,
                                      deterministic=True)
                    actions.append(int(a))
                    new_states.append(ls)
                lstm_states = new_states
                episode_starts = np.zeros((1,), dtype=bool)
                chosen = majority_vote(actions, n_actions)
            elif method == "probs":
                chosen = averaged_probs(models, state, n_actions)
            else:  # method == "vote", non-recurrent
                actions = []
                for m in models:
                    a, _ = m.predict(state, deterministic=True)
                    actions.append(int(a))
                chosen = majority_vote(actions, n_actions)
            state, _, done, _, _ = env.step(chosen)

        values = list(map(float, env.daily_values))
        btc_prices = btc_prices_from_price_array(test_price, env.btc_index)
        btc_prices_aligned = btc_prices[env.lookback - 1 : env.lookback - 1 + len(values)]
        btc_curve = btc_eq_curve(values, btc_prices_aligned)

        curve = np.asarray(values)
        scaled = curve * (last_capital / curve[0])
        chained_curve.extend(scaled[1:].tolist())
        last_capital = float(scaled[-1])

        scaled_btc = btc_curve * (last_btc_stack / btc_curve[0])
        chained_btc.extend(scaled_btc[1:].tolist())
        last_btc_stack = float(scaled_btc[-1])

        per_window.append({
            "window": w,
            "trades": int(env.trade_count),
            "time_in_market": float(env.time_in_market),
            "btc_final_window": float(btc_curve[-1] / btc_curve[0]),
        })
        print(f"  window {w}: btc_mult {btc_curve[-1]/btc_curve[0]:.3f}  "
              f"trades {env.trade_count}  TIM {env.time_in_market*100:.1f}%")

    arr_btc = np.asarray(chained_btc)
    yrs = len(arr_btc) / 365.0
    total_trades = int(sum(w["trades"] for w in per_window))
    res = {
        "ensemble_seeds": seeds,
        "exp_source": exp,
        "train_years": train_years,
        "decision_freq": decision_freq,
        "recurrent": recurrent,
        "method": method,
        "n_windows": len(per_window),
        "n_actions": n_actions if per_window else None,
        "trades": total_trades,
        "trades_per_year": float(total_trades / yrs) if yrs > 0 else 0.0,
        "time_in_market": float(np.mean([w["time_in_market"] for w in per_window])),
        "values": chained_curve,
        "btc_values": chained_btc,
        "btc_final": float(arr_btc[-1]),
        "btc_max_drawdown": btc_max_drawdown(arr_btc),
        "btc_cagr": btc_cagr(arr_btc),
        "per_window": per_window,
    }
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=str, default="0,1,2",
                   help="Comma-separated seeds to ensemble (must have trained models in --exp).")
    p.add_argument("--exp", type=str, required=True,
                   help="Source exp dir under trained_models/finrl_x/exp_<exp>/")
    p.add_argument("--train-years", type=int, default=4,
                   help="Match training-time --train-years.")
    p.add_argument("--data-path", type=str, default=None,
                   help="Match training-time --data-path (e.g. 3-asset CSV).")
    p.add_argument("--decision-freq", type=int, default=30,
                   help="Match training-time --decision-freq.")
    p.add_argument("--algo", choices=["ppo", "sac"], default="ppo",
                   help="Match training-time --algo.")
    p.add_argument("--recurrent", action="store_true",
                   help="Load RecurrentPPO models (the E.13/E.14 setup).")
    p.add_argument("--method", choices=["vote", "probs"], default="vote",
                   help="vote: majority of argmax actions. probs: avg action-probs then argmax.")
    p.add_argument("--out-exp", type=str, default=None,
                   help="Sub-dir to save results.json. Defaults to '<exp>-ens-<seeds>'.")
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    out_exp = args.out_exp or f"{args.exp}-ens-{'-'.join(map(str, seeds))}"
    print(f"Ensemble backtest: seeds={seeds}  source={args.exp}  "
          f"recurrent={args.recurrent}  method={args.method}")
    res = ensemble_walkforward(
        seeds, args.exp, args.train_years, method=args.method,
        data_path=args.data_path, decision_freq=args.decision_freq,
        recurrent=args.recurrent, algo=args.algo,
    )
    print()
    print(f"Ensemble BTC final: {res['btc_final']:.3f}  CAGR {res['btc_cagr']:+.2f}%")
    print(f"Trades total:       {res['trades']}  ({res['trades_per_year']:.1f}/yr)")
    print(f"TIM:                {res['time_in_market']*100:.1f}%")
    print(f"BTC max drawdown:   {res['btc_max_drawdown']:.2f}%")

    out_dir = Path("trained_models/finrl_x") / f"exp_{out_exp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"walkforward_seeds_{'_'.join(map(str, seeds))}.json"
    save_results(out_dir / fname, res)
    print(f"Saved: {out_dir / fname}")


if __name__ == "__main__":
    main()
