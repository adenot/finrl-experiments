"""E.25 — augment the 3-asset crypto dataset with cross-market MACRO regime features.

The pure-crypto frontier is mapped (E.16–E.24): E.17 is the best signal but is
regime-fragile, and its 36.6% drawdown is the price of the return (E.19/E.24a/E.24c
triangulated). The remaining lever with real upside is a *genuinely orthogonal*
signal source the crypto price history can't contain. This adds the smallest such
set — macro risk-on/off — chosen to attack the binding constraint (the agent has
no view of the macro regime, so it can't tell when to favour BTC over high-beta
ETH/SOL that crash harder vs BTC in risk-off).

Design choices (deliberately disciplined after E.18, where a blanket 4-feature dump
HURT):
* **Augment, don't rebuild.** We load the *exact* committed crypto CSV and add only
  macro columns, so the 12 crypto features stay byte-identical and the E.25-vs-E.17
  ablation is clean (one variable: macro features present or not).
* **Minimal, orthogonal, stationary-friendly set** (3 features, broadcast onto every
  ticker row per date exactly like ``eth_btc_log``):
    - ``qqq_mom_30``  — 30-day log return of QQQ (Nasdaq-100): macro risk momentum.
    - ``dxy_mom_30``  — 30-day log return of DXY (US dollar index): risk-off proxy
                        (dollar strength ↔ crypto risk-off).
    - ``vix_lvl``     — VIX close: the fear/volatility regime gauge.
* **No look-ahead.** Macro series are reindexed onto a full daily calendar and
  forward-filled (weekends/holidays carry the last *prior* close), then momentum is
  the trailing 30-calendar-day change — both use only data ≤ the bar, matching how
  the crypto ``*_mom_30`` features are computed.

Run from project root::

    python -m data.add_macro_features \
        --in data/crypto_btc_eth_sol_processed.csv \
        --out data/crypto_btc_eth_sol_macro_processed.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import yfinance as yf

# Macro symbols (yfinance) and the feature each contributes. Kept tiny on purpose.
MACRO_SYMBOLS = {"QQQ": "qqq", "DX-Y.NYB": "dxy", "^VIX": "vix"}


def _fetch_close(symbol: str, start: str, end: str) -> pd.Series:
    raw = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if raw is None or raw.empty:
        raise SystemExit(f"yfinance returned no data for {symbol}")
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):  # MultiIndex when symbol list
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index)
    return close.astype(float)


def build_macro_features(dates: list[str]) -> pd.DataFrame:
    """Return a per-date DataFrame of macro features aligned to ``dates`` (the
    crypto calendar). Computed on a full daily calendar with forward-fill so the
    7-day crypto calendar gets the last available weekday close (no look-ahead)."""
    d = pd.to_datetime(sorted(dates))
    lead = d.min() - pd.Timedelta(days=60)  # warmup for the 30d momentum
    cal = pd.date_range(lead, d.max(), freq="D")

    feats = {"date": [dt.strftime("%Y-%m-%d") for dt in d]}
    for sym, name in MACRO_SYMBOLS.items():
        s = _fetch_close(sym, lead.strftime("%Y-%m-%d"),
                         (d.max() + pd.Timedelta(days=2)).strftime("%Y-%m-%d"))
        s = s.reindex(cal).ffill()  # carry last weekday close onto every calendar day
        if name == "vix":
            vals = s.reindex(d)
            feats["vix_lvl"] = vals.to_numpy()
        else:
            mom = np.log(s / s.shift(30))
            feats[f"{name}_mom_30"] = mom.reindex(d).to_numpy()
    out = pd.DataFrame(feats)
    # Defensive warmup fill (first ≤30 rows of momentum); WF training starts well
    # past this, so it only touches pre-2020-06 bars.
    for c in out.columns:
        if c != "date":
            out[c] = out[c].bfill().ffill()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="data/crypto_btc_eth_sol_processed.csv")
    p.add_argument("--out", default="data/crypto_btc_eth_sol_macro_processed.csv")
    args = p.parse_args()

    df = pd.read_csv(args.inp)
    base_cols = list(df.columns)
    dates = sorted(df["date"].unique())
    print(f"[macro] base dataset {args.inp}: {len(df)} rows, "
          f"{df['date'].nunique()} dates {dates[0]} → {dates[-1]}")

    macro = build_macro_features(dates)
    macro_cols = [c for c in macro.columns if c != "date"]
    print(f"[macro] features: {macro_cols}")
    for c in macro_cols:
        nan = int(macro[c].isna().sum())
        print(f"    {c}: range [{macro[c].min():.4f}, {macro[c].max():.4f}]  NaN={nan}")

    merged = df.merge(macro, on="date", how="left")
    # Broadcast already done (one macro row per date → merges onto all tickers).
    assert len(merged) == len(df), "merge changed row count"
    assert not merged[macro_cols].isna().any().any(), "macro NaNs after merge"
    # Keep base column order, append macro columns at the end.
    merged = merged[base_cols + macro_cols]
    merged.to_csv(args.out, index=False)
    print(f"[macro] wrote → {args.out}  ({len(merged)} rows, +{len(macro_cols)} cols)")


if __name__ == "__main__":
    main()
