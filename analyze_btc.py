"""BTC-denominated comparison of promoted strategies.

The project's goal is to grow a BTC stack, not a USD bag. This script re-bases
every strategy's daily equity curve by dividing through the BTC/USD price, so
all strategies start at 1.0 "BTC-equivalent" units and the final number reads
"how many BTC did we end with" (regardless of the USD price level).

A pure BTC buy-and-hold sits at exactly 1.0 forever. A strategy beats it if
its BTC-denominated curve climbs above 1.0; it underperforms if it drops below.

Two horizons:
  * Single-split (2025-02-12 → 2026-05-14, ~457 days)
  * Walk-forward chain (2023-01 → 2026-05, ~1217 days, 7 windows stitched)

For each horizon the script prints a quarterly breakdown: end-of-quarter BTC
holdings per strategy. Multi-seed strategies are averaged across seeds first.

Usage::

    python -m analyze_btc                 # both horizons
    python -m analyze_btc --single-only
    python -m analyze_btc --wf-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_CSV = Path("data/crypto_btc_eth_processed.csv")
TRAINED = Path("trained_models")

SINGLE_TEST_START = "2025-02-12"
WF_TEST_START = "2023-01-01"


def _load_btc_prices() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    btc = df[df["tic"] == "BTC"].sort_values("date").reset_index(drop=True)
    btc["date"] = pd.to_datetime(btc["date"])
    return btc[["date", "close"]].rename(columns={"close": "btc_usd"})


def _load_values(path: Path) -> np.ndarray:
    return np.asarray(json.load(open(path))["values"], dtype=float)


def _seed_curves(pattern_dir: Path, file_name: str = "results.json") -> list[np.ndarray]:
    """Load every seed_*/results.json under pattern_dir."""
    curves = []
    for sd in sorted(pattern_dir.glob("seed_*")):
        rj = sd / file_name
        if rj.exists():
            curves.append(_load_values(rj))
    return curves


def _wf_curves(pattern_dir: Path) -> list[np.ndarray]:
    """Walk-forward chained curves are saved as walkforward_seed_N.json."""
    curves = []
    for f in sorted(pattern_dir.glob("walkforward_seed_*.json")):
        curves.append(_load_values(f))
    return curves


def _mean_curve(curves: list[np.ndarray]) -> np.ndarray:
    if not curves:
        return np.array([])
    L = min(len(c) for c in curves)
    return np.mean(np.stack([c[:L] for c in curves]), axis=0)


def _strategies_single() -> dict[str, np.ndarray]:
    """Mean USD-equity curves for each strategy on the single test split."""
    out: dict[str, np.ndarray] = {}

    # Legacy USD-reward winners (kept for direct comparison vs the BTC-reward version).
    v1 = _seed_curves(TRAINED / "finrl_v1" / "exp_2.4-N7")
    if v1:
        out["v1 N=7 (USD reward)"] = _mean_curve(v1)

    x = _seed_curves(TRAINED / "finrl_x" / "exp_2.4-N3")
    if x:
        out["FinRL-X N=3 (USD reward)"] = _mean_curve(x)

    # Phase A.1 — BTC-numéraire reward.
    v1_btc = _seed_curves(TRAINED / "finrl_v1" / "exp_1.4-btc-num")
    if v1_btc:
        out["v1 N=7 (BTC reward)"] = _mean_curve(v1_btc)

    x_btc = _seed_curves(TRAINED / "finrl_x" / "exp_1.4-btc-num")
    if x_btc:
        out["FinRL-X N=3 (BTC reward)"] = _mean_curve(x_btc)

    # Phase B.2/B.3 — relative-strength + drawdown + regime state.
    v1_rs = _seed_curves(TRAINED / "finrl_v1" / "exp_4.3-relstrength")
    if v1_rs:
        out["v1 N=7 (relstrength)"] = _mean_curve(v1_rs)

    x_rs = _seed_curves(TRAINED / "finrl_x" / "exp_4.3-relstrength")
    if x_rs:
        out["FinRL-X N=3 (relstrength)"] = _mean_curve(x_rs)

    # Phase B.4 — extended (2017+) data + 12 indicators + BTC reward (still PPO).
    v1_ext = _seed_curves(TRAINED / "finrl_v1" / "exp_0.6-extended-data")
    if v1_ext:
        out["v1 N=7 (ext data PPO)"] = _mean_curve(v1_ext)

    x_ext = _seed_curves(TRAINED / "finrl_x" / "exp_0.6-extended-data")
    if x_ext:
        out["FinRL-X N=3 (ext data PPO)"] = _mean_curve(x_ext)

    # Phase C.1 — SAC swap on the same extended-data + relstrength setup.
    v1_sac = _seed_curves(TRAINED / "finrl_v1" / "exp_3.1-sac")
    if v1_sac:
        out["v1 N=7 (SAC)"] = _mean_curve(v1_sac)

    x_sac = _seed_curves(TRAINED / "finrl_x" / "exp_3.1-sac")
    if x_sac:
        out["FinRL-X N=3 (SAC)"] = _mean_curve(x_sac)

    mom = _seed_curves(TRAINED / "baselines" / "exp_5.3-mom90-freq7")
    if mom:
        out["Momentum L=90 F=7"] = _mean_curve(mom)

    cons_dirs = sorted((TRAINED / "baselines").glob("exp_consensus-s*-v1N7-momL90F7"))
    cons_dirs = [d for d in cons_dirs if not d.name.endswith("-wf")]
    cons_curves = []
    for d in cons_dirs:
        for sd in sorted(d.glob("seed_*")):
            rj = sd / "results.json"
            if rj.exists():
                cons_curves.append(_load_values(rj))
    if cons_curves:
        out["Strict consensus"] = _mean_curve(cons_curves)

    return out


def _strategies_wf() -> dict[str, np.ndarray]:
    """Mean USD-equity walk-forward chained curves per strategy."""
    out: dict[str, np.ndarray] = {}

    # Legacy USD-reward winners.
    v1 = _wf_curves(TRAINED / "finrl_v1" / "exp_2.4-N7-wf")
    if v1:
        out["v1 N=7 (USD reward)"] = _mean_curve(v1)

    x = _wf_curves(TRAINED / "finrl_x" / "exp_2.4-N3-wf")
    if x:
        out["FinRL-X N=3 (USD reward)"] = _mean_curve(x)

    # Phase A.1 — BTC-numéraire reward.
    v1_btc = _wf_curves(TRAINED / "finrl_v1" / "exp_1.4-btc-num-wf")
    if v1_btc:
        out["v1 N=7 (BTC reward)"] = _mean_curve(v1_btc)

    x_btc = _wf_curves(TRAINED / "finrl_x" / "exp_1.4-btc-num-wf")
    if x_btc:
        out["FinRL-X N=3 (BTC reward)"] = _mean_curve(x_btc)

    # Phase B.2/B.3 — relative-strength + drawdown + regime state.
    v1_rs = _wf_curves(TRAINED / "finrl_v1" / "exp_4.3-relstrength-wf")
    if v1_rs:
        out["v1 N=7 (relstrength)"] = _mean_curve(v1_rs)

    x_rs = _wf_curves(TRAINED / "finrl_x" / "exp_4.3-relstrength-wf")
    if x_rs:
        out["FinRL-X N=3 (relstrength)"] = _mean_curve(x_rs)

    # Phase B.4 — extended (2017+) data WF, 14 windows, PPO.
    v1_ext = _wf_curves(TRAINED / "finrl_v1" / "exp_0.6-extended-data-wf")
    if v1_ext:
        out["v1 N=7 (ext data PPO)"] = _mean_curve(v1_ext)

    x_ext = _wf_curves(TRAINED / "finrl_x" / "exp_0.6-extended-data-wf")
    if x_ext:
        out["FinRL-X N=3 (ext data PPO)"] = _mean_curve(x_ext)

    # Phase C.1 — SAC WF.
    v1_sac = _wf_curves(TRAINED / "finrl_v1" / "exp_3.1-sac-wf")
    if v1_sac:
        out["v1 N=7 (SAC)"] = _mean_curve(v1_sac)

    x_sac = _wf_curves(TRAINED / "finrl_x" / "exp_3.1-sac-wf")
    if x_sac:
        out["FinRL-X N=3 (SAC)"] = _mean_curve(x_sac)

    # Phase E.1 — Monthly cadence SAC (decision_freq=30).
    v1_mon = _wf_curves(TRAINED / "finrl_v1" / "exp_3.2-sac-monthly-wf")
    if v1_mon:
        out["v1 N=30 (SAC monthly)"] = _mean_curve(v1_mon)

    x_mon = _wf_curves(TRAINED / "finrl_x" / "exp_3.2-sac-monthly-wf")
    if x_mon:
        out["FinRL-X N=30 (SAC monthly)"] = _mean_curve(x_mon)

    mom = _wf_curves(TRAINED / "baselines" / "exp_5.3-mom90-freq7")
    if mom:
        out["Momentum L=90 F=7"] = _mean_curve(mom)

    cons_dirs = sorted((TRAINED / "baselines").glob("exp_consensus-s*-v1N7-momL90F7-wf"))
    cons_curves = []
    for d in cons_dirs:
        for f in sorted(d.glob("walkforward_seed_*.json")):
            cons_curves.append(_load_values(f))
    if cons_curves:
        out["Strict consensus"] = _mean_curve(cons_curves)

    return out


def _to_btc_curve(usd_values: np.ndarray, btc_df: pd.DataFrame,
                  start_date: str) -> pd.DataFrame:
    """Map a USD-equity curve to a dated BTC-denominated curve, normalised
    so the first bar = 1.0 BTC-equivalent.
    """
    start = pd.Timestamp(start_date)
    btc_window = btc_df[btc_df["date"] >= start].reset_index(drop=True)
    L = min(len(usd_values), len(btc_window))
    usd_values = usd_values[:L]
    btc_window = btc_window.iloc[:L].copy()

    btc_eq_raw = usd_values / btc_window["btc_usd"].to_numpy()
    btc_eq = btc_eq_raw / btc_eq_raw[0]  # normalise to 1.0 at start

    return pd.DataFrame({"date": btc_window["date"], "btc": btc_eq})


def _quarterly_breakdown(btc_curve: pd.DataFrame) -> pd.DataFrame:
    """End-of-quarter BTC holdings + per-quarter growth %."""
    df = btc_curve.copy()
    df["quarter"] = df["date"].dt.to_period("Q")
    agg = df.groupby("quarter").agg(
        start_date=("date", "first"),
        end_date=("date", "last"),
        end_btc=("btc", "last"),
    ).reset_index()
    agg["prev_btc"] = agg["end_btc"].shift(1).fillna(1.0)
    agg["delta_pct"] = (agg["end_btc"] / agg["prev_btc"] - 1.0) * 100
    return agg


def _print_quarter_table(strategies: dict[str, np.ndarray], btc_df: pd.DataFrame,
                         start_date: str, header: str) -> dict[str, pd.DataFrame]:
    print(f"\n{'='*88}\n{header}\n{'='*88}")
    breakdowns: dict[str, pd.DataFrame] = {}
    for name, curve in strategies.items():
        breakdowns[name] = _quarterly_breakdown(_to_btc_curve(curve, btc_df, start_date))

    # Build wide table: quarters as rows, strategies as columns (end_btc).
    quarters = breakdowns[next(iter(breakdowns))]["quarter"].astype(str).tolist()
    wide = pd.DataFrame({"quarter": quarters})
    for name, br in breakdowns.items():
        wide[name] = br["end_btc"].round(4).tolist()
    print("\nEnd-of-quarter BTC stack (start = 1.0000):\n")
    print(wide.to_string(index=False))

    print("\nPer-quarter Δ BTC %:\n")
    pct = pd.DataFrame({"quarter": quarters})
    for name, br in breakdowns.items():
        pct[name] = br["delta_pct"].round(2).tolist()
    print(pct.to_string(index=False))

    # Final numbers + summary
    final = {name: br["end_btc"].iloc[-1] for name, br in breakdowns.items()}
    n_periods_yr = 4
    print(f"\nFinal BTC stack (vs 1.0 baseline = pure BTC HODL):")
    n_quarters = len(quarters)
    n_years = n_quarters / n_periods_yr
    for name, val in sorted(final.items(), key=lambda kv: -kv[1]):
        cagr = (val ** (1 / n_years) - 1) * 100
        delta = (val - 1.0) * 100
        print(f"  {name:<22}  {val:>7.4f} BTC   ({delta:+.2f}% vs HODL,  BTC-CAGR {cagr:+.2f}%)")

    return breakdowns


def _plot(strategies: dict[str, np.ndarray], btc_df: pd.DataFrame,
          start_date: str, title: str, out_path: Path):
    plt.figure(figsize=(12, 6))
    plt.axhline(1.0, color="black", linestyle="--", linewidth=1, label="HODL BTC = 1.000")
    for name, curve in strategies.items():
        c = _to_btc_curve(curve, btc_df, start_date)
        plt.plot(c["date"], c["btc"], label=name, linewidth=1.5)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Portfolio (BTC-equivalent, start = 1.0)")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"\n  chart → {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-only", action="store_true")
    ap.add_argument("--wf-only", action="store_true")
    args = ap.parse_args()

    btc = _load_btc_prices()

    if not args.wf_only:
        s_single = _strategies_single()
        _print_quarter_table(s_single, btc, SINGLE_TEST_START,
                             header=f"Single-split test  {SINGLE_TEST_START} → end")
        _plot(s_single, btc, SINGLE_TEST_START,
              title="BTC-denominated equity — single split (2025-02-12 → 2026-05)",
              out_path=Path("trained_models/btc_compare_single.png"))

    if not args.single_only:
        s_wf = _strategies_wf()
        _print_quarter_table(s_wf, btc, WF_TEST_START,
                             header=f"Walk-forward chain  {WF_TEST_START} → end")
        _plot(s_wf, btc, WF_TEST_START,
              title="BTC-denominated equity — walk-forward chain (2023-01 → 2026-05)",
              out_path=Path("trained_models/btc_compare_wf.png"))


if __name__ == "__main__":
    main()
