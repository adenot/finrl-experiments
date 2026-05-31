"""Honest OOS ensemble eval + EVAL bootstrap noise band for E.29/E.30.

Wraps ``select_ensemble_oos.ensemble_walkforward_oos`` (the no-peek crowd vote)
and, per the E.16–E.31 handover promotion bar, prints the circular block
bootstrap CI and P(final<1.0) on the chained daily BTC-equivalent curve — so a
result is never promoted on a point estimate inside the noise band.

Usage::

    python -m eval_e2930 --exp 3.29-qrdqn-3asset-wf --algo qrdqn \\
        --train-years 4 --seed-pool 0-9 --top-k 10
    python -m eval_e2930 --exp 3.30-cont-3asset-3yr-wf --recurrent --continuous \\
        --train-years 3 --seed-pool 0-9 --top-k 10
"""
from __future__ import annotations

import argparse

import numpy as np

from diagnostics_eval import circular_block_bootstrap
from select_ensemble_oos import ensemble_walkforward_oos, _parse_seed_pool
from shared.btc_metrics import btc_cagr, btc_max_drawdown


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--seed-pool", default="0-9")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--train-years", type=int, default=4)
    p.add_argument("--decision-freq", type=int, default=30)
    p.add_argument("--data-path", default="data/crypto_btc_eth_sol_processed.csv")
    p.add_argument("--recurrent", action="store_true")
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--algo", default="ppo")
    p.add_argument("--no-cash", action="store_true")
    p.add_argument("--expanding", action="store_true")
    args = p.parse_args()

    pool = _parse_seed_pool(args.seed_pool)
    print(f"OOS ensemble  exp={args.exp}  pool={pool}  top_k={args.top_k}  "
          f"train_years={args.train_years}  algo={args.algo}  "
          f"{'continuous' if args.continuous else 'discrete'}")
    res = ensemble_walkforward_oos(
        pool, args.exp, top_k=args.top_k, train_years=args.train_years,
        discrete=not args.continuous, data_path=args.data_path,
        decision_freq=args.decision_freq, recurrent=args.recurrent,
        algo=args.algo, no_cash=args.no_cash, expanding=args.expanding,
    )
    curve = np.asarray(res["btc_values"], dtype=np.float64)
    dd = res["btc_max_drawdown"]
    cagr = res["btc_cagr"]
    calmar = cagr / dd if dd > 1e-9 else float("nan")

    print("\n=== HONEST OOS ENSEMBLE (no test-set peek) ===")
    print(f"  BTC final:   {res['btc_final']:.3f}   (1.0 = HODL BTC)")
    print(f"  BTC CAGR:    {cagr:+.2f}%")
    print(f"  BTC maxDD:   {dd:.1f}%")
    print(f"  Calmar:      {calmar:.3f}")
    print(f"  Trades/yr:   {res['trades_per_year']:.1f}")
    print(f"  Time in mkt: {res['time_in_market']:.2f}")

    print("\n=== EVAL bootstrap noise band (circular block, 10k resamples) ===")
    r = np.diff(np.log(curve))
    rng = np.random.default_rng(0)
    for block in (30, 90):
        finals = circular_block_bootstrap(r, block=block, n=10000, rng=rng)
        p5, p50, p95 = np.percentile(finals, [5, 50, 95])
        p_loss = float(np.mean(finals < 1.0))
        print(f"  block={block:>2}d:  median {p50:.3f}   90% CI [{p5:.3f}, {p95:.3f}]   "
              f"P(final<1.0 = lost BTC) {p_loss:5.1%}")

    print("\n  per-window:")
    for w in res["per_window"]:
        print(f"    w{w['window']}: seeds {w['selected_seeds']}  "
              f"btc_mult {w['btc_final_window']:.3f}  trades {w['trades']}")


if __name__ == "__main__":
    main()
