"""E.31 per-window hedge check — is the E.17/E.28 anti-correlation structural?

The blend's robustness claim rests on E.17 (BTC-defensive) and E.28 (alt-aggressive) being
anti-correlated. Chain totals show it; this checks it WINDOW-BY-WINDOW: in the windows where
one policy loses (mult<1), does the other win (mult>1)? If they hedge consistently across all
12 walk-forward windows (not just the two chain totals), the diversification is structural and
E.31 is promotable. If they lose together in several windows, the hedge has holes.

For each (policy, chain) it pulls the honest crowd-vote per-window BTC multiplier
(ensemble_walkforward_oos res['per_window']), aligns E.17 vs E.28 per window, and reports the
correlation, the count of opposite-direction windows, and any both-lose windows.
"""
from __future__ import annotations

import numpy as np

from select_ensemble_oos import ensemble_walkforward_oos
from shared.data_utils import load_data
from shared.walkforward import iter_windows

DATA = "data/crypto_btc_eth_sol_processed.csv"
CONFIGS = {
    "2024-26 (BTC dominates)": {"ty": 4,
        "E.17": ("3.17b-ddpen015-3asset-wf", 20), "E.28": ("3.28-boot64-3asset-wf", 10)},
    "2023-26 (alts rip)": {"ty": 3,
        "E.17": ("3.21-3yr-ddpen015-wf", 20), "E.28": ("3.28-boot64-3asset-3yr-wf", 10)},
}


def per_window_mults(exp, ty, n):
    res = ensemble_walkforward_oos(seed_pool=list(range(n)), exp=exp, top_k=n, train_years=ty,
        data_path=DATA, decision_freq=30, recurrent=True, discrete=True, algo="ppo")
    return [w["btc_final_window"] for w in res["per_window"]]


def main():
    df = load_data(DATA)
    all_a, all_b = [], []   # pooled log-mults across all windows of both chains
    for chain, cfg in CONFIGS.items():
        a = per_window_mults(*( (cfg["E.17"][0], cfg["ty"], cfg["E.17"][1]) ))
        b = per_window_mults(*( (cfg["E.28"][0], cfg["ty"], cfg["E.28"][1]) ))
        wins = [(sorted(te["date"].unique())[0], sorted(te["date"].unique())[-1])
                for _, te in iter_windows(df, train_years=cfg["ty"])]
        n = min(len(a), len(b), len(wins))
        a, b, wins = a[:n], b[:n], wins[:n]
        print(f"\n[{chain}]")
        print(f"  {'window':<26}{'E.17':>8}{'E.28':>8}  hedge?")
        opp = both_lose = 0
        for i in range(n):
            d0, d1 = wins[i]
            la, lb = a[i] - 1, b[i] - 1
            if (la < 0) != (lb < 0):
                tag = "opposite ✓" if (la < 0 or lb < 0) else "both up"
                opp += 1 if (la < 0 or lb < 0) else 0
            elif la < 0 and lb < 0:
                tag = "BOTH LOSE ✗"; both_lose += 1
            else:
                tag = "both up"
            print(f"  w{i} {d0}->{d1:<10}{a[i]:>8.3f}{b[i]:>8.3f}  {tag}")
        # correlation of per-window log-multipliers
        la = np.log(np.asarray(a)); lb = np.log(np.asarray(b))
        corr = float(np.corrcoef(la, lb)[0, 1]) if len(a) > 2 else float("nan")
        lose_windows = [i for i in range(n) if a[i] < 1]
        hedged = sum(1 for i in lose_windows if b[i] > 1)
        print(f"  --> corr(E.17,E.28) per-window log-mult = {corr:+.2f}  "
              f"| windows E.17 loses: {len(lose_windows)}, of which E.28 wins: {hedged}  "
              f"| both-lose windows: {both_lose}")
        all_a += list(la); all_b += list(lb)
    pooled = float(np.corrcoef(all_a, all_b)[0, 1])
    bl = sum(1 for x, y in zip(all_a, all_b) if x < 0 and y < 0)
    print(f"\n=== POOLED across all {len(all_a)} windows: corr = {pooled:+.2f}, "
          f"both-lose windows = {bl}/{len(all_a)} ===")
    print("HEDGE HOLDS (promote) if corr is clearly negative AND both-lose windows are rare." )


if __name__ == "__main__":
    main()
