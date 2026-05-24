"""Rank trained seeds in a walk-forward exp and select the best ensemble.

Bridges the gap between "you trained 10 seeds" and "use exactly these 3 in
production". Reads ``walkforward_seed_*.json`` files under
``trained_models/finrl_x/exp_<exp>/``, ranks by BTC final, and (optionally)
backtests every 3-combination of the top-K seeds via ``ensemble_backtest`` to
find the actual best ensemble.

Why this exists: on a fresh retraining run, the top-3 seeds will NOT be the
same integers as the canonical E.14 ensemble (16, 7, 0) — SB3/PyTorch random
init isn't deterministic across machines and library versions. The right way
to ship is "train N seeds, rank them, pick the top-K, ensemble".

Usage::

    # Rank seeds in an exp dir (cheap — reads only the saved JSONs)
    python -m select_ensemble --exp 3.14-recurrent-3asset-wf

    # Also auto-test every 3-combo from top-5 (runs ensemble_backtest C(5,3)=10 times)
    python -m select_ensemble --exp 3.14-recurrent-3asset-wf \\
        --top-k 5 --test-ensembles \\
        --data-path data/crypto_btc_eth_sol_processed.csv \\
        --recurrent --decision-freq 30 --train-years 4
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path


def rank_seeds(exp: str) -> list[dict]:
    """Read all walkforward_seed_*.json under the exp dir and rank by BTC final."""
    base = Path("trained_models/finrl_x") / f"exp_{exp}"
    if not base.exists():
        raise SystemExit(f"Exp dir not found: {base}")
    rows = []
    for f in sorted(base.glob("walkforward_seed_*.json")):
        seed = int(f.stem.split("_")[-1])
        r = json.loads(f.read_text())
        rows.append({
            "seed": seed,
            "btc_final": float(r["btc_final"]),
            "btc_cagr": float(r.get("btc_cagr", 0.0)),
            "trades": int(r.get("trades", 0)),
            "btc_max_drawdown": float(r.get("btc_max_drawdown", 0.0)),
            "tim": float(r.get("time_in_market", 0.0)),
        })
    rows.sort(key=lambda x: -x["btc_final"])
    return rows


def print_ranking(rows: list[dict], top_k: int) -> None:
    print(f'{"rank":>4}  {"seed":>4}  {"btc_final":>9}  {"CAGR":>8}  {"trades":>6}  {"maxDD":>7}  {"TIM":>5}')
    print("-" * 60)
    for i, r in enumerate(rows):
        marker = "  ★" if i < top_k else ""
        print(
            f'{i+1:>4}  {r["seed"]:>4}  {r["btc_final"]:>8.3f}x  '
            f'{r["btc_cagr"]:>+7.2f}%  {r["trades"]:>6}  '
            f'{r["btc_max_drawdown"]:>6.1f}%  {r["tim"]*100:>4.1f}%{marker}'
        )


def _warn_ties(rows: list[dict], top_k: int) -> None:
    """Detect seeds that converged to the same policy (identical BTC final).

    In E.14, seeds 3, 4, 9 all hit exactly 1.554 — three seeds, one effective
    policy. Including all three in an ensemble buys no diversity. Warn so the
    user can substitute a different seed from the next tier.
    """
    top = rows[:top_k]
    by_btc: dict[float, list[int]] = {}
    for r in top:
        by_btc.setdefault(round(r["btc_final"], 4), []).append(r["seed"])
    duplicates = [(b, seeds) for b, seeds in by_btc.items() if len(seeds) > 1]
    if duplicates:
        print()
        print("⚠ Tied BTC-final seeds in top-K (likely converged to same policy):")
        for b, seeds in duplicates:
            print(f"  BTC {b:.4f}: seeds {seeds}")
        print("  Consider including only ONE of each tied group in the ensemble.")


def test_all_combos(
    rows: list[dict], top_k: int, exp: str,
    train_years: int, data_path: str | None, decision_freq: int,
    recurrent: bool, algo: str,
) -> tuple[tuple[int, ...], dict]:
    """Run ensemble_walkforward for every 3-combo from top-K. Return the best."""
    from ensemble_backtest import ensemble_walkforward

    candidate_seeds = [r["seed"] for r in rows[:top_k]]
    print()
    print(f"Testing all 3-combos from top-{top_k} seeds: {candidate_seeds}")
    print(f'{"combo":<25}  {"BTC final":>9}  {"CAGR":>8}  {"trades/yr":>9}  {"maxDD":>7}')
    print("-" * 70)
    best_combo: tuple[int, ...] | None = None
    best_res: dict | None = None
    for combo in combinations(candidate_seeds, 3):
        res = ensemble_walkforward(
            list(combo), exp,
            train_years=train_years, method="vote",
            data_path=data_path, decision_freq=decision_freq,
            recurrent=recurrent, algo=algo,
        )
        # ensemble_walkforward prints its own per-window lines; print our summary
        # under the same header table for at-a-glance comparison.
        print(
            f"{str(list(combo)):<25}  {res['btc_final']:>8.3f}x  "
            f"{res['btc_cagr']:>+7.2f}%  {res['trades_per_year']:>8.1f}  "
            f"{res['btc_max_drawdown']:>6.1f}%"
        )
        if best_res is None or res["btc_final"] > best_res["btc_final"]:
            best_combo = combo
            best_res = res
    assert best_combo is not None and best_res is not None
    return best_combo, best_res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True,
                   help="Exp dir name (without 'exp_' prefix), e.g. 3.14-recurrent-3asset-wf")
    p.add_argument("--top-k", type=int, default=3,
                   help="Top-K seeds to highlight (default 3) / draw combos from (with --test-ensembles)")
    p.add_argument("--test-ensembles", action="store_true",
                   help="Actually backtest every 3-combo from top-K to find the empirical best ensemble. "
                        "Requires matching --data-path / --recurrent / --decision-freq / --train-years.")
    p.add_argument("--train-years", type=int, default=4)
    p.add_argument("--data-path", type=str, default=None)
    p.add_argument("--decision-freq", type=int, default=30)
    p.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    p.add_argument("--recurrent", action="store_true")
    args = p.parse_args()

    rows = rank_seeds(args.exp)
    if not rows:
        raise SystemExit(f"No walkforward_seed_*.json files in exp_{args.exp}")
    print(f"Found {len(rows)} seeds in exp_{args.exp}")
    print()
    print_ranking(rows, args.top_k)
    _warn_ties(rows, args.top_k)

    # Always print the default top-K ensemble command.
    top_seeds = [r["seed"] for r in rows[: args.top_k]]
    print()
    print(f"Default top-{args.top_k} ensemble command:")
    cmd = [
        "python -m ensemble_backtest",
        f"--exp {args.exp}",
        f"--seeds {','.join(map(str, top_seeds))}",
        f"--train-years {args.train_years}",
        f"--decision-freq {args.decision_freq}",
    ]
    if args.data_path:
        cmd.append(f"--data-path {args.data_path}")
    if args.recurrent:
        cmd.append("--recurrent")
    print("  " + " \\\n    ".join(cmd))

    if args.test_ensembles:
        best_combo, best_res = test_all_combos(
            rows, args.top_k, args.exp,
            args.train_years, args.data_path, args.decision_freq,
            args.recurrent, args.algo,
        )
        print()
        print("=" * 70)
        print(f"BEST ensemble: seeds {list(best_combo)}")
        print(f"  BTC final:  {best_res['btc_final']:.3f}")
        print(f"  CAGR:       {best_res['btc_cagr']:+.2f}%")
        print(f"  Trades/yr:  {best_res['trades_per_year']:.1f}")
        print(f"  Max DD:     {best_res['btc_max_drawdown']:.1f}%")


if __name__ == "__main__":
    main()
