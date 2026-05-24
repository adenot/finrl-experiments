"""Ensemble backtest — load top-K trained PPO discrete policies per window,
take majority vote of their predicted actions at each decision step.

Goal: smooth out seed-to-seed noise; combine seeds that win in different
regimes into a more robust policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from finrl_x.env_weight import WeightCryptoEnv
from shared.btc_metrics import (
    btc_eq_curve,
    btc_max_drawdown,
    btc_cagr,
    btc_metrics,
    btc_prices_from_price_array,
)
from shared.data_utils import load_data, df_to_arrays, INDICATORS
from shared.runs import run_dir, save_results
from shared.walkforward import iter_windows


def majority_vote(actions: list[int]) -> int:
    counts = np.bincount(actions, minlength=3)
    return int(np.argmax(counts))


def averaged_probs(models, state: np.ndarray) -> int:
    """Average action probabilities across models, return argmax.

    PPO's CategoricalDistribution exposes .distribution.probs via
    model.policy.get_distribution(obs).
    """
    import torch
    probs_sum = np.zeros(3, dtype=np.float64)
    for m in models:
        obs_tensor, _ = m.policy.obs_to_tensor(state)
        with torch.no_grad():
            dist = m.policy.get_distribution(obs_tensor)
            probs = dist.distribution.probs.cpu().numpy().ravel()
        probs_sum += probs
    return int(np.argmax(probs_sum))


def ensemble_walkforward(seeds: list[int], exp: str, train_years: int = 4,
                          method: str = "vote") -> dict:
    df = load_data()
    chained_curve: list[float] = [1_000_000.0]
    chained_btc: list[float] = [1.0]
    last_capital = 1_000_000.0
    last_btc_stack = 1.0
    per_window: list[dict] = []

    for w, (tr, te) in enumerate(iter_windows(df, train_years=train_years)):
        _, train_tech = df_to_arrays(tr, INDICATORS)
        test_price, test_tech = df_to_arrays(te, INDICATORS)
        tmax = np.max(np.abs(train_tech), axis=0)
        tscale = np.where(tmax > 1e-6, tmax, 1.0)

        models = []
        for s in seeds:
            mp = Path(f"trained_models/finrl_x/exp_{exp}/window_{w}/seed_{s}/ppo_btc_eth.zip")
            if not mp.exists():
                print(f"  [warn] missing window {w} seed {s}")
                continue
            models.append(PPO.load(str(mp)))
        if not models:
            continue

        env = WeightCryptoEnv(
            config={"price_array": test_price, "tech_array": test_tech, "tech_scale": tscale},
            lookback=1, initial_capital=1_000_000,
            buy_cost_pct=0.001, sell_cost_pct=0.001,
            decision_freq=30, discrete=True,
        )
        state, _ = env.reset(seed=0)
        done = False
        while not done:
            if method == "probs":
                chosen = averaged_probs(models, state)
            else:
                actions = []
                for m in models:
                    a, _ = m.predict(state, deterministic=True)
                    actions.append(int(a))
                chosen = majority_vote(actions)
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
        print(f"  window {w}: btc_mult {btc_curve[-1]/btc_curve[0]:.3f}  trades {env.trade_count}  TIM {env.time_in_market*100:.1f}%")

    arr_btc = np.asarray(chained_btc)
    res = {
        "ensemble_seeds": seeds,
        "exp_source": exp,
        "train_years": train_years,
        "n_windows": len(per_window),
        "trades": int(sum(w["trades"] for w in per_window)),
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
    p.add_argument("--exp", type=str, default="3.6b-4yr-net16-wf")
    p.add_argument("--train-years", type=int, default=4)
    p.add_argument("--out-exp", type=str, default="3.7-ensemble-wf",
                   help="Sub-dir under trained_models/finrl_x/ for results.json")
    p.add_argument("--method", choices=["vote", "probs"], default="vote",
                   help="vote: majority of argmax actions. probs: avg action-probs then argmax.")
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"Ensemble backtest: seeds={seeds}  source={args.exp}  train_years={args.train_years}  method={args.method}")
    res = ensemble_walkforward(seeds, args.exp, args.train_years, method=args.method)
    print()
    print(f"Ensemble BTC final: {res['btc_final']:.3f}  CAGR {res['btc_cagr']:+.2f}%")
    print(f"Trades total:       {res['trades']}  ({res['trades']/(res['n_windows']*0.5):.1f}/yr)")
    print(f"TIM:                {res['time_in_market']*100:.1f}%")

    out_dir = Path("trained_models/finrl_x") / f"exp_{args.out_exp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_results(out_dir / f"walkforward_seeds_{'_'.join(map(str, seeds))}.json", res)
    print(f"Saved: {out_dir / f'walkforward_seeds_{chr(95).join(map(str, seeds))}.json'}")


if __name__ == "__main__":
    main()
