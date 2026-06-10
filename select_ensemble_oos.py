"""Honest walk-forward ensemble selection — no test-set peeking.

The canonical ensemble pipeline (``select_ensemble.py`` + ``ensemble_backtest``)
picks the seed triple by scoring every combination on the *full* OOS chain and
keeping the best. That number is real but optimistic: the seeds are chosen with
knowledge of the test windows they're then scored on (the "methodology debt"
flagged in PROMOTED_SIGNALS § E.14).

This module removes the peek. It runs the same per-window majority vote, but at
each window ``w`` it selects the seed set using **only windows < w** — each
seed's realised per-window BTC multiplier on the *past*, never the window being
scored. Window 0 has no past, so it falls back to the full crowd. The reported
``btc_final`` / drawdown / Calmar are therefore a trustworthy out-of-sample
estimate of "train N seeds, pick the K that have done best so far, vote them".

Usage::

    python -m select_ensemble_oos --exp 3.17-ddpen-3asset-wf \\
        --seed-pool 0-9 --top-k 3 --recurrent \\
        --data-path data/crypto_btc_eth_sol_processed.csv \\
        --decision-freq 30 --train-years 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ensemble_backtest import _load_model, majority_vote
from finrl_x.env_weight import WeightCryptoEnv
from finrl_x.train import model_filename
from shared.btc_metrics import (
    btc_eq_curve,
    btc_max_drawdown,
    btc_cagr,
    btc_prices_from_price_array,
)
from shared.data_utils import load_data, df_to_arrays, btc_column_index, get_indicators
from shared.walkforward import iter_windows


def _parse_seed_pool(spec: str) -> list[int]:
    """'0-9' → [0..9]; '0,3,6' → [0,3,6]; mix allowed."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def read_per_window_btc(exp: str, seed_pool: list[int]) -> dict[int, dict[int, float]]:
    """seed -> {window -> per-window BTC multiplier} from each seed's results.json.

    The per-window results.json ``btc_final`` is that window's own multiplier
    (curve normalised to 1.0 at window open), so chaining = product across
    windows. Missing files are skipped (the seed simply can't be ranked for that
    window and is treated as multiplier 1.0 = neutral)."""
    base = Path("trained_models/finrl_x") / f"exp_{exp}"
    out: dict[int, dict[int, float]] = {}
    for s in seed_pool:
        per_win: dict[int, float] = {}
        for rj in sorted(base.glob(f"window_*/seed_{s}/results.json")):
            w = int(rj.parent.parent.name.split("_")[-1])
            try:
                per_win[w] = float(json.loads(rj.read_text())["btc_final"])
            except (KeyError, json.JSONDecodeError):
                continue
        out[s] = per_win
    return out


def votes_to_weights(actions: list[int], n_actions: int, crypto_num: int,
                     mode: str, btc_index: int = 0) -> np.ndarray:
    """E.32 — aggregate discrete seed votes into a fractional target-weight vector.

    ``weighted``: allocate by raw vote share. Each asset gets its share of the
    vote; the cash share (votes for action == crypto_num) is the implicit
    remainder. Pure proportional sizing by crowd agreement.

    ``weighted-btc``: decisive-with-BTC-fallback. The plurality action keeps its
    conviction share c = votes(a*)/K; the remaining (1−c) disagreement capital is
    parked in BTC — the zero-drawdown numéraire asset (E.24a insight: cash, not
    BTC, is the directional bet) — instead of being split among disputed assets.
    A plurality cash vote keeps c in cash, remainder in BTC.
    """
    counts = np.bincount(np.asarray(actions, dtype=int), minlength=n_actions)
    k = counts.sum()
    weights = np.zeros(crypto_num, dtype=np.float64)
    if mode == "weighted":
        weights = counts[:crypto_num].astype(np.float64) / k
        return weights
    if mode == "weighted-btc":
        a_star = int(np.argmax(counts))  # ties → lowest index, same as majority_vote
        conviction = float(counts[a_star]) / k
        if a_star < crypto_num:
            weights[a_star] = conviction
            weights[btc_index] += 1.0 - conviction
        else:  # plurality = cash: keep conviction in cash, park the rest in BTC
            weights[btc_index] = 1.0 - conviction
        return weights
    raise ValueError(f"unknown vote mode: {mode!r}")


def _select_for_window(w: int, seed_pool: list[int], top_k: int,
                       per_window_btc: dict[int, dict[int, float]]) -> list[int]:
    """Rank seeds by cumulative BTC multiplier over windows < w; return top_k.

    Window 0 (no past) → full crowd. This is the only honest information set:
    we never look at window w itself."""
    if w == 0:
        return list(seed_pool)
    scored = []
    for s in seed_pool:
        prod = 1.0
        for pw in range(w):
            prod *= per_window_btc.get(s, {}).get(pw, 1.0)
        scored.append((prod, s))
    scored.sort(key=lambda t: -t[0])
    return [s for _, s in scored[:top_k]]


def ensemble_walkforward_oos(seed_pool: list[int], exp: str, top_k: int = 3,
                             train_years: int = 4, data_path: str | None = None,
                             decision_freq: int = 30, recurrent: bool = False,
                             algo: str = "ppo", discrete: bool = True,
                             no_cash: bool = False, expanding: bool = False,
                             vote_mode: str = "majority") -> dict:
    df = load_data(data_path) if data_path else load_data()
    btc_index = btc_column_index(df)
    per_window_btc = read_per_window_btc(exp, seed_pool)
    fname = model_filename(algo, recurrent)

    chained_curve: list[float] = [1_000_000.0]
    chained_btc: list[float] = [1.0]
    last_capital = 1_000_000.0
    last_btc_stack = 1.0
    per_window: list[dict] = []
    n_actions = None

    for w, (tr, te) in enumerate(iter_windows(df, train_years=train_years,
                                              expanding=expanding)):
        sel = _select_for_window(w, seed_pool, top_k, per_window_btc)
        inds = get_indicators(tr)
        _, train_tech = df_to_arrays(tr, inds)
        test_price, test_tech = df_to_arrays(te, inds)
        tmax = np.max(np.abs(train_tech), axis=0)
        tscale = np.where(tmax > 1e-6, tmax, 1.0)

        models = []
        for s in sel:
            mp = Path(f"trained_models/finrl_x/exp_{exp}/window_{w}/seed_{s}/{fname}.zip")
            if mp.exists():
                models.append(_load_model(mp, recurrent, algo=algo))
        if not models:
            continue

        env = WeightCryptoEnv(
            config={"price_array": test_price, "tech_array": test_tech,
                    "tech_scale": tscale, "btc_index": btc_index},
            lookback=1, initial_capital=1_000_000,
            buy_cost_pct=0.001, sell_cost_pct=0.001,
            decision_freq=decision_freq, discrete=discrete,
            no_cash=no_cash,
        )
        n_actions = int(env.action_space.n) if discrete else None
        state, _ = env.reset(seed=0)
        lstm_states = [None] * len(models)
        episode_starts = np.ones((1,), dtype=bool) if recurrent else None

        done = False
        while not done:
            actions = []
            new_states = []
            for i, m in enumerate(models):
                a, ls = m.predict(state, state=lstm_states[i],
                                  episode_start=episode_starts,
                                  deterministic=True)
                actions.append(a)
                new_states.append(ls)
            if recurrent:
                lstm_states = new_states
                episode_starts = np.zeros((1,), dtype=bool)
            if discrete and vote_mode == "majority":
                chosen = majority_vote([int(a) for a in actions], n_actions)
            elif discrete:
                # E.32 — fractional execution of the vote distribution; the env
                # accepts a length-N float vector directly in discrete mode.
                chosen = votes_to_weights([int(a) for a in actions], n_actions,
                                          env.crypto_num, vote_mode,
                                          btc_index=btc_index)
            else:
                # Continuous: average the raw action vectors across seeds; the
                # env's softmax then maps the consensus to target weights.
                chosen = np.mean([np.asarray(a, dtype=np.float64).ravel()
                                  for a in actions], axis=0)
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
            "selected_seeds": sel,
            "trades": int(env.trade_count),
            "time_in_market": float(env.time_in_market),
            "btc_final_window": float(btc_curve[-1] / btc_curve[0]),
        })
        print(f"  window {w}: seeds {sel}  btc_mult {btc_curve[-1]/btc_curve[0]:.3f}  "
              f"trades {env.trade_count}")

    arr_btc = np.asarray(chained_btc)
    yrs = len(arr_btc) / 365.0
    total_trades = int(sum(w["trades"] for w in per_window))
    return {
        "mode": "oos_walkforward_selection",
        "vote_mode": vote_mode,
        "seed_pool": seed_pool,
        "top_k": top_k,
        "exp_source": exp,
        "n_windows": len(per_window),
        "trades": total_trades,
        "trades_per_year": float(total_trades / yrs) if yrs > 0 else 0.0,
        "time_in_market": float(np.mean([w["time_in_market"] for w in per_window])) if per_window else 0.0,
        "btc_values": chained_btc,
        "btc_final": float(arr_btc[-1]),
        "btc_max_drawdown": btc_max_drawdown(arr_btc),
        "btc_cagr": btc_cagr(arr_btc),
        "per_window": per_window,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=str, required=True)
    p.add_argument("--seed-pool", type=str, default="0-9",
                   help="Seeds to choose from, e.g. '0-9' or '0,3,6'.")
    p.add_argument("--top-k", type=int, default=3,
                   help="How many seeds to vote each window (selected from the past).")
    p.add_argument("--train-years", type=int, default=4)
    p.add_argument("--decision-freq", type=int, default=30)
    p.add_argument("--data-path", type=str, default=None)
    p.add_argument("--recurrent", action="store_true")
    p.add_argument("--algo", type=str, default="ppo")
    p.add_argument("--continuous", action="store_true",
                   help="Models use the continuous softmax-weight action space "
                        "(no --discrete at train time). Ensemble averages weight vectors.")
    p.add_argument("--no-cash", action="store_true",
                   help="E.24c — models trained with --no-cash (Discrete(N), no cash slot).")
    p.add_argument("--expanding", action="store_true",
                   help="E.27 — models trained with --expanding (match the test schedule).")
    p.add_argument("--vote-mode", choices=["majority", "weighted", "weighted-btc"],
                   default="majority",
                   help="E.32 — how to aggregate discrete seed votes: 'majority' "
                        "(winner-take-all, the historical behaviour), 'weighted' "
                        "(allocate by vote share), 'weighted-btc' (plurality asset "
                        "gets its conviction share, disagreement parked in BTC).")
    p.add_argument("--out", type=str, default=None,
                   help="Save the full result dict (incl. daily btc_values for the "
                        "bootstrap CI) to this JSON path.")
    args = p.parse_args()

    seed_pool = _parse_seed_pool(args.seed_pool)
    print(f"OOS walk-forward selection: pool={seed_pool} top_k={args.top_k} "
          f"exp={args.exp} vote_mode={args.vote_mode}")
    res = ensemble_walkforward_oos(
        seed_pool, args.exp, top_k=args.top_k, train_years=args.train_years,
        discrete=not args.continuous,
        data_path=args.data_path, decision_freq=args.decision_freq,
        recurrent=args.recurrent, algo=args.algo, no_cash=args.no_cash,
        expanding=args.expanding, vote_mode=args.vote_mode,
    )
    dd = res["btc_max_drawdown"]; c = res["btc_cagr"]
    calmar = c / dd if dd > 1e-9 else float("nan")
    print("\n=== HONEST OOS ENSEMBLE (no test-set peek) ===")
    print(f"  BTC final:   {res['btc_final']:.3f}")
    print(f"  BTC CAGR:    {c:+.2f}%")
    print(f"  BTC maxDD:   {dd:.1f}%")
    print(f"  Calmar:      {calmar:.3f}")
    print(f"  Trades/yr:   {res['trades_per_year']:.1f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res))
        print(f"  Saved:       {args.out}")


if __name__ == "__main__":
    main()
