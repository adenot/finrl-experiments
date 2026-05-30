"""E.31 — regime-diversified blend of the two mirror-image policies (no retrain).

E.28's 2024-26 collapse (0.669) vs its 2023-26 win (2.423), set against E.17's
opposite profile (1.545 / 0.857), shows E.17 (BTC-defensive) and E.28 (alt-aggressive)
win in OPPOSITE regimes — they are anti-correlated across the two chains. A single
static allocator can't win both; but a *blend* of two anti-correlated allocators might.

This tests a daily-rebalanced w·E.17 + (1-w)·E.28 portfolio of the two honest
crowd-vote BTC-equivalent curves, on BOTH chains, with the EVAL bootstrap noise band
(P(final<1.0) and the CI). Zero retraining — both model sets already exist. The
question: does the blend clear HODL on BOTH chains, and is its noise band tighter than
either standalone (the signature of genuine diversification, not point-estimate luck)?
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from select_ensemble_oos import ensemble_walkforward_oos
from shared.btc_metrics import btc_max_drawdown, btc_cagr

DATA = "data/crypto_btc_eth_sol_processed.csv"
CACHE = Path("trained_models/diagnostics")

# (exp, train_years, seed_pool, label) for each leg on each chain.
LEGS = {
    "2024-26 (BTC dominates)": {
        "E.17": ("3.17b-ddpen015-3asset-wf", 4, 20),
        "E.28": ("3.28-boot64-3asset-wf", 4, 10),
    },
    "2023-26 (alts rip)": {
        "E.17": ("3.21-3yr-ddpen015-wf", 3, 20),
        "E.28": ("3.28-boot64-3asset-3yr-wf", 3, 10),
    },
}


def get_curve(exp, train_years, n_seeds):
    cache_f = CACHE / f"curve_{exp}.json"
    if cache_f.exists():
        return np.asarray(json.loads(cache_f.read_text())["btc_values"], dtype=np.float64)
    res = ensemble_walkforward_oos(seed_pool=list(range(n_seeds)), exp=exp, top_k=n_seeds,
        train_years=train_years, data_path=DATA, decision_freq=30,
        recurrent=True, discrete=True, algo="ppo")
    cache_f.write_text(json.dumps({"btc_values": res["btc_values"]}))
    return np.asarray(res["btc_values"], dtype=np.float64)


def metrics(curve):
    dd = btc_max_drawdown(curve)
    c = btc_cagr(curve)
    return curve[-1], c, dd, (c / dd if dd > 1e-9 else float("nan"))


def boot_p_loss(curve, rng, block=90, n=10000):
    r = np.diff(np.log(curve)); T = len(r); nb = int(np.ceil(T / block))
    out = np.empty(n)
    for i in range(n):
        s = rng.integers(0, T, size=nb)
        idx = (s[:, None] + np.arange(block)[None, :]).ravel() % T
        out[i] = np.exp(r[idx[:T]].sum())
    p5, p95 = np.percentile(out, [5, 95])
    return float(np.mean(out < 1.0)), p5, p95


def blend(cA, cB, w=0.5):
    """Daily-rebalanced w·A + (1-w)·B portfolio of two BTC-eq curves."""
    n = min(len(cA), len(cB))
    cA, cB = cA[:n], cB[:n]
    sA = np.diff(cA) / cA[:-1]
    sB = np.diff(cB) / cB[:-1]
    blended = w * sA + (1 - w) * sB
    return np.concatenate([[1.0], np.cumprod(1.0 + blended)])


def main():
    rng = np.random.default_rng(0)
    print(f"{'chain / strategy':<40}{'final':>8}{'CAGR':>9}{'MaxDD':>8}{'Calmar':>8}{'P(lose)':>9}{'90% CI':>16}")
    for chain, legs in LEGS.items():
        c17 = get_curve(*legs["E.17"])
        c28 = get_curve(*legs["E.28"])
        rows = [("E.17 (BTC-defensive)", c17), ("E.28 (alt-aggressive)", c28)]
        for w, name in [(0.5, "BLEND 50/50"), (0.4, "BLEND 40/60 (alt-tilt)"),
                        (0.6, "BLEND 60/40 (btc-tilt)")]:
            rows.append((name, blend(c17, c28, w)))
        print(f"\n[{chain}]")
        for name, curve in rows:
            fin, cagr, dd, cal = metrics(curve)
            p, p5, p95 = boot_p_loss(curve, rng)
            print(f"  {name:<38}{fin:>8.3f}{cagr:>8.1f}%{dd:>7.1f}%{cal:>8.2f}{p:>8.0%}"
                  f"   [{p5:.2f},{p95:.2f}]")


if __name__ == "__main__":
    main()
