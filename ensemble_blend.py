"""E.31 — proper two-sleeve ensemble backtest of the mirror-image policies.

Supersedes the quick `blend_test.py` probe. Runs a deployable two-sleeve portfolio:
  sleeve A = E.17 (BTC-defensive crowd vote), sleeve B = E.28 (alt-aggressive crowd vote),
target weight w on A. Two meta-rebalance modes:
  * buy-and-hold  — split w/(1-w) once, let the sleeves run (zero meta-cost);
  * monthly       — rebalance back to w/(1-w) every `decision_freq` days, charging a
                    realistic proportional cost on the meta-turnover.
Because the two sleeves are anti-correlated across regimes, monthly rebalancing should earn
a rebalancing premium (trim the sleeve that ran, add the laggard) — net of cost.

Reports final BTC stack / CAGR / MaxDD / Calmar and the EVAL bootstrap noise band
(P(final<1.0), 90% CI) on BOTH chains, sweeping w. The promotion question: which (w, mode)
clears HODL on BOTH chains with the lowest worst-chain P(lose-BTC)?

Run:  python -m ensemble_blend
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shared.btc_metrics import btc_max_drawdown, btc_cagr

CACHE = Path("trained_models/diagnostics")
DECISION_FREQ = 30
META_COST = 0.001  # 10 bps per side on meta-rebalance turnover (20 bps round-trip)

CHAINS = {
    "2024-26 (BTC dominates)": {"E.17": "3.17b-ddpen015-3asset-wf",
                                "E.28": "3.28-boot64-3asset-wf"},
    "2023-26 (alts rip)":      {"E.17": "3.21-3yr-ddpen015-wf",
                                "E.28": "3.28-boot64-3asset-3yr-wf"},
}


def load_curve(exp):
    return np.asarray(json.loads((CACHE / f"curve_{exp}.json").read_text())["btc_values"],
                      dtype=np.float64)


def simulate(cA, cB, w, rebalance_days, cost=META_COST):
    """Two-sleeve portfolio. rebalance_days=0 → buy-and-hold; else rebalance every k days."""
    n = min(len(cA), len(cB))
    rA = cA[1:n] / cA[:n - 1]
    rB = cB[1:n] / cB[:n - 1]
    vA, vB = w, 1.0 - w
    out = [1.0]
    for t in range(n - 1):
        vA *= rA[t]
        vB *= rB[t]
        total = vA + vB
        if rebalance_days and (t + 1) % rebalance_days == 0:
            targetA = w * total
            delta = abs(targetA - vA)          # notional shifted between sleeves
            total -= 2 * cost * delta           # sell one side + buy the other
            vA, vB = w * total, (1.0 - w) * total
        out.append(total)
    return np.asarray(out)


def boot(curve, rng, block=90, n=10000):
    r = np.diff(np.log(curve)); T = len(r); nb = int(np.ceil(T / block))
    f = np.empty(n)
    for i in range(n):
        s = rng.integers(0, T, size=nb)
        idx = (s[:, None] + np.arange(block)[None, :]).ravel() % T
        f[i] = np.exp(r[idx[:T]].sum())
    p5, p95 = np.percentile(f, [5, 95])
    return float(np.mean(f < 1.0)), p5, p95


def row(name, curve, rng):
    dd = btc_max_drawdown(curve); c = btc_cagr(curve)
    cal = c / dd if dd > 1e-9 else float("nan")
    p, p5, p95 = boot(curve, rng)
    return (f"  {name:<30}{curve[-1]:>8.3f}{c:>8.1f}%{dd:>7.1f}%{cal:>7.2f}"
            f"{p:>8.0%}   [{p5:.2f},{p95:.2f}]")


def main():
    rng = np.random.default_rng(0)
    W_SWEEP = [0.4, 0.5, 0.6, 0.7]
    # collect worst-chain P(lose) per (w, mode) to pick the most robust config
    summary = {}
    for chain, legs in CHAINS.items():
        cA, cB = load_curve(legs["E.17"]), load_curve(legs["E.28"])
        print(f"\n[{chain}]   (HODL = 1.000)")
        print(f"  {'strategy':<30}{'final':>8}{'CAGR':>8}{'MaxDD':>7}{'Calmar':>7}{'P(lose)':>8}{'   90% CI':>14}")
        print(row("E.17 alone", cA, rng))
        print(row("E.28 alone", cB, rng))
        for w in W_SWEEP:
            for mode, days in (("hold", 0), ("monthly", DECISION_FREQ)):
                cur = simulate(cA, cB, w, days)
                label = f"blend w={w:.1f} {mode}"
                print(row(label, cur, rng))
                key = (w, mode)
                p, _, _ = boot(cur, np.random.default_rng(1))
                summary.setdefault(key, {})[chain] = (cur[-1], p)

    print("\n=== ROBUSTNESS SUMMARY — beats HODL on BOTH chains, ranked by worst-chain P(lose) ===")
    rankable = []
    for (w, mode), per in summary.items():
        finals = [v[0] for v in per.values()]; ploses = [v[1] for v in per.values()]
        both_win = all(f > 1.0 for f in finals)
        rankable.append((max(ploses), both_win, w, mode, finals, ploses))
    rankable.sort(key=lambda x: (not x[1], x[0]))  # both-win first, then lowest worst P(lose)
    chains = list(CHAINS.keys())
    print(f"  {'config':<22}{chains[0][:11]:>14}{chains[1][:11]:>14}{'worst P(lose)':>15}{'both>HODL':>11}")
    for worst_p, both_win, w, mode, finals, ploses in rankable:
        cfg = f"w={w:.1f} {mode}"
        print(f"  {cfg:<22}{finals[0]:>7.3f}({ploses[0]:.0%}){finals[1]:>8.3f}({ploses[1]:.0%})"
              f"{worst_p:>13.0%}{'  YES' if both_win else '   no':>11}")


if __name__ == "__main__":
    main()
