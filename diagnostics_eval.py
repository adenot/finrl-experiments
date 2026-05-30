"""Diagnostics — establish a noise band, and probe vol-targeting (no-leverage sizing).

Two near-free diagnostics on the EXISTING promoted artifacts (zero retraining):

  1. Bootstrap CIs on the honest crowd-vote BTC stack (the never-run ROADMAP D.4).
     Circular block bootstrap (Politis-Romano) of the chained daily BTC-equivalent
     log-returns -> distribution of final BTC stack, P(final < 1.0), and CIs on
     CAGR / MaxDD / Calmar. Answers: is "E.17 fails on 2023-26" statistically
     separable from HODL given only ~5-7 windows? And what is the noise band that
     every future experiment's promotion should clear?

  2. Vol-targeting / position-sizing (no leverage) overlay test on the same curve.
     The policy's BTC-equivalent daily return r_t is scaled by g_t:
       - DIAGNOSTIC (mean-1x): g rescaled to mean 1.0 (transient >1x allowed) to
         isolate whether TIMING alone moves the CAGR/DD frontier at constant avg
         exposure.
       - DEPLOYABLE (no leverage): g_t in [0,1] = fraction in the policy's pick,
         (1-g_t) blended back into BTC (the safe numeraire). This is exactly the
         fractional position-sizing the user authorized: de-risk toward BTC when
         vol is high. Causal target (expanding median), no look-ahead.

Run:  python -m diagnostics_eval
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from select_ensemble_oos import ensemble_walkforward_oos
from shared.btc_metrics import btc_max_drawdown, btc_cagr

DATA = "data/crypto_btc_eth_sol_processed.csv"
CACHE = Path("trained_models/diagnostics")
CACHE.mkdir(parents=True, exist_ok=True)

# The chains under test. Each is the honest 20-seed crowd vote (top_k=20 = all vote).
CHAINS = {
    "E.17  2024-26 (4yr, favorable)": dict(exp="3.17b-ddpen015-3asset-wf", train_years=4),
    "E.21  2023-26 (3yr, regime test)": dict(exp="3.21-3yr-ddpen015-wf", train_years=3),
    "E.14  2024-26 (4yr, prior champ)": dict(exp="3.14-recurrent-3asset-wf", train_years=4),
    "E.14  2023-26 (3yr, prior champ)": dict(exp="3.14-recurrent-3asset-wf-3yr", train_years=3),
}
COMMON = dict(seed_pool=list(range(20)), top_k=20, recurrent=True, discrete=True,
              data_path=DATA, decision_freq=30, algo="ppo")


def get_curve(name: str, cfg: dict) -> np.ndarray | None:
    """Reconstruct (and cache) the honest crowd-vote chained daily BTC curve."""
    slug = cfg["exp"].replace("/", "_")
    cache_f = CACHE / f"curve_{slug}.json"
    if cache_f.exists():
        return np.asarray(json.loads(cache_f.read_text())["btc_values"], dtype=np.float64)
    try:
        res = ensemble_walkforward_oos(exp=cfg["exp"], train_years=cfg["train_years"], **COMMON)
    except Exception as e:  # missing seeds / dir
        print(f"  !! could not reconstruct {name}: {e}")
        return None
    cache_f.write_text(json.dumps({"btc_values": res["btc_values"],
                                   "btc_final": res["btc_final"]}))
    return np.asarray(res["btc_values"], dtype=np.float64)


def circular_block_bootstrap(log_rets: np.ndarray, block: int, n: int, rng) -> np.ndarray:
    """Return n bootstrapped FINAL stacks (= exp(sum of resampled daily log-rets))."""
    T = len(log_rets)
    n_blocks = int(np.ceil(T / block))
    finals = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, T, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % T
        finals[i] = np.exp(log_rets[idx[:T]].sum())
    return finals


def vol_target(curve: np.ndarray, vol_win: int = 30):
    """Return (diag_mean1_curve, deployable_curve, mean_exposure_deployable)."""
    r = np.diff(np.log(curve))
    # trailing realized vol, shifted 1 step => strictly causal (no look-ahead)
    vol = np.array([np.std(r[max(0, t - vol_win):t]) if t >= 5 else np.nan
                    for t in range(len(r))])
    med0 = np.nanmedian(vol[np.isfinite(vol)][:vol_win]) if np.isfinite(vol).any() else 1.0
    vol = np.where(np.isfinite(vol), vol, med0)
    vol = np.clip(vol, 1e-6, None)
    # causal target = expanding median of realized vol up to t-1
    sigma_t = np.array([np.median(vol[:max(1, t)]) for t in range(len(vol))])

    g_raw = sigma_t / vol
    # DIAGNOSTIC: rescale to exactly mean 1.0 (isolates timing/shape, allows >1x)
    g_mean1 = g_raw / np.mean(g_raw)
    diag = np.concatenate([[1.0], np.exp(np.cumsum(g_mean1 * r))])
    # DEPLOYABLE no-leverage: g in [0,1] = blend policy pick with holding BTC
    g_dep = np.clip(g_raw, 0.0, 1.0)
    dep = np.concatenate([[1.0], np.exp(np.cumsum(g_dep * r))])
    return diag, dep, float(np.mean(g_dep))


def calmar(curve: np.ndarray) -> float:
    dd = btc_max_drawdown(curve)
    return btc_cagr(curve) / dd if dd > 1e-9 else float("nan")


def main():
    rng = np.random.default_rng(0)
    print("Reconstructing honest 20-seed crowd-vote curves (cached after first run)...\n")
    curves = {name: get_curve(name, cfg) for name, cfg in CHAINS.items()}

    print("\n" + "=" * 78)
    print("DIAGNOSTIC 1 — BOOTSTRAP NOISE BAND on the honest crowd-vote BTC stack")
    print("=" * 78)
    print("Circular block bootstrap of chained daily BTC log-returns, 10k resamples.\n")
    for name, curve in curves.items():
        if curve is None:
            continue
        r = np.diff(np.log(curve))
        point = float(curve[-1])
        print(f"{name}")
        print(f"   point estimate: final BTC {point:.3f}   CAGR {btc_cagr(curve):+.1f}%   "
              f"MaxDD {btc_max_drawdown(curve):.1f}%   Calmar {calmar(curve):.2f}   (T={len(r)}d)")
        for block in (30, 90):
            finals = circular_block_bootstrap(r, block=block, n=10000, rng=rng)
            p5, p50, p95 = np.percentile(finals, [5, 50, 95])
            p_loss = float(np.mean(finals < 1.0))
            print(f"   block={block:>2}d:  median {p50:.3f}   90% CI [{p5:.3f}, {p95:.3f}]   "
                  f"P(final<1.0 = lost BTC) {p_loss:5.1%}")
        print()

    print("=" * 78)
    print("DIAGNOSTIC 2 — VOL-TARGETING / POSITION-SIZING overlay (no retrain)")
    print("=" * 78)
    print("g_t scales the policy's BTC-eq return. mean-1x = timing-only frontier probe;")
    print("deployable = g in [0,1], blend toward BTC (no leverage, user-authorized).\n")
    print(f"{'chain':<34}{'variant':<14}{'final':>8}{'CAGR':>9}{'MaxDD':>8}{'Calmar':>8}")
    for name, curve in curves.items():
        if curve is None:
            continue
        diag, dep, mean_exp = vol_target(curve)
        rows = [("baseline", curve), ("mean-1x diag", diag),
                (f"deploy g<=1", dep)]
        for label, c in rows:
            extra = f"  (avg exp {mean_exp:.2f})" if label.startswith("deploy") else ""
            print(f"{name:<34}{label:<14}{c[-1]:>8.3f}{btc_cagr(c):>8.1f}%"
                  f"{btc_max_drawdown(c):>7.1f}%{calmar(c):>8.2f}{extra}")
        print()


if __name__ == "__main__":
    main()
