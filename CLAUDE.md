# FinRL BTC/ETH Trading Project

## Purpose

Reinforcement learning for profitable BTC/ETH trading. The goal is **growing a BTC stack** — measured in BTC, not USD. USD is treated as just another asset to rotate into/out of; "growing 1 BTC into N BTC over 3 years" is the success criterion, regardless of BTC's USD price. A USD-denominated return that's worse than HODL-BTC over the same period is *worse than doing nothing*, even if the USD number looks positive.

## Architecture

The project hosts **multiple parallel implementations** of an RL crypto allocator so they can be benchmarked head-to-head on identical data, splits, and transaction costs.

```
finrl/
├── data/
│   ├── crypto_btc_eth_raw.csv          # Raw BTC/ETH daily OHLCV (Jan 2021 – Feb 2026)
│   └── crypto_btc_eth_processed.csv    # Cleaned + 8 technical indicators
├── shared/
│   └── data_utils.py                   # load_data / df_to_arrays / split_data / INDICATORS
├── finrl_v1/                           # FinRL classic — units-based action
│   ├── env_crypto.py                   #   action = quantity to trade per asset
│   ├── train.py
│   └── backtest.py
├── finrl_x/                            # FinRL-X-style — weight-based action
│   ├── env_weight.py                   #   action → softmax → target portfolio weights
│   ├── train.py
│   └── backtest.py
├── compare.py                          # Run both on test set, print unified metrics
├── trained_models/
│   ├── finrl_v1/                       # v1 model + best_model + logs + backtest.png
│   └── finrl_x/                        # FinRL-X model + best_model + logs + backtest.png
├── requirements.txt
└── setup.sh                            # One-shot venv + pip install (pinned Homebrew Python)
```

Run modules from the project root with `python -m`:

```
source .venv/bin/activate
python -m finrl_v1.train       # train v1
python -m finrl_v1.backtest    # backtest v1
python -m finrl_x.train        # train FinRL-X
python -m finrl_x.backtest     # backtest FinRL-X
python -m compare              # side-by-side metrics + chart
```

## Key Design Decisions

- **Two assets**: BTC-USD and ETH-USD, daily OHLCV. Until 2026-05 the dataset shipped as a single synthetic asset (the BTC/ETH ratio); exp/0.5 replaced that with separate BTC and ETH series so signals are 3-state ({long BTC, long ETH, cash}) instead of binary (long spread / cash). The previous single-asset file is preserved at `data/crypto_btc_eth_ratio_processed.csv` for audit. Rebuild with `python -m data.build_dataset --start 2021-01-01 --end <today>`.
- **Indicators**: MACD, Bollinger (upper/lower), RSI-30, CCI-30, DX-30, SMA-30, SMA-60 — computed via `stockstats`.
- **Train/test split**: Train through 2025-02-11, test from 2025-02-12. Exact day counts depend on the current dataset build (with 2026-05 data: 1503 train days, 457 test days; the original ratio file had 1501 / 374).
- **RL framework**: Stable-Baselines3. Current agent: PPO. SAC and A2C are drop-in replacements.

### v1 vs FinRL-X — what's actually different

| Dimension          | `finrl_v1` (CryptoEnv)                        | `finrl_x` (WeightCryptoEnv)                              |
|--------------------|------------------------------------------------|----------------------------------------------------------|
| Action semantics   | Quantity to buy/sell per asset (clipped)       | Raw scores → softmax (with implicit cash logit) → target weights |
| Step rule          | Apply trade, capped by cash/holdings           | Rebalance to target weights, fees on \|Δnotional\|       |
| Reward             | PnL × 2⁻¹⁶ (linear) — *USD-numéraire, slated for replacement in Phase A.1* | log(equity_t / equity_{t-1}) — compounding-natural, *USD-numéraire, slated for replacement in Phase A.1* |
| Cash handling      | Implicit residual                              | Explicit slot in the softmax                             |
| Architectural lineage | FinRL `env_multiple_crypto.py` (Gymnasium-ported) | FinRL-X weight-centric architecture (paper arXiv:2603.21330) |

The same `data_utils` and the same train/test split feed both, so backtest deltas reflect *modeling choices*, not data plumbing.

## Conventions

- Activate venv before running: `source .venv/bin/activate`
- Run modules with `python -m <package>.<module>` from project root (not `python finrl_v1/train.py`)
- All data files go in `data/`
- All model artifacts go in `trained_models/<version>/`
- Each version's env is the single source of truth for that trading environment — don't share env code across versions
- When adding features/indicators, update `shared/data_utils.py` (the `INDICATORS` list) and regenerate the processed CSV
- New version of the agent? Add a sibling package `finrl_<name>/` with its own `env*.py`, `train.py`, `backtest.py`, and a `trained_models/finrl_<name>/` artifact dir. Then add a row to `compare.py`.

## Current State

Both v1 and FinRL-X PPO baselines train and backtest end-to-end. The full experiment plan
lives in `ROADMAP.md` — read it before proposing new work.

## Running experiments

`ROADMAP.md` is the source of truth for what's worth running and in what order. Default
sprint order: instrumentation → reward shaping → action-space → algorithm → features →
benchmarks → robustness.

### Workflow per experiment

All experiments live on `main`. No experiment branches. Code changes and
artifact dirs are the audit trail — never delete an experiment's
artifact dir even if the experiment lost. **Promotion rule:** an
experiment wins only if it improves ≥2 of {BTC stack, BTC-MaxDD,
Trades/yr} without hurting the third by more than its noise band. Pure
return wins (USD or BTC) are suspect.

1. **Read `ROADMAP.md`**, pick the experiment, note its ID (e.g. `1.4 — BTC-numéraire reward`).
2. **Implement against both `finrl_v1` and `finrl_x`** unless the experiment is explicitly
   flagged "v1-only" or "X-only" in the roadmap. Symmetry is the whole point of having
   parallel implementations.
3. **Vary one thing at a time.** Don't bundle a reward change with a hyperparameter change.
   If two things both look promising, run each separately under different exp IDs.
4. **Train at least 3 seeds.** Append `--seed N` and run per seed, saving to
   `trained_models/<version>/exp_<id>/seed_<N>/`.
5. **Backtest** with the matching `python -m <version>.backtest --exp <id>` flag. Each
   seed's metrics get logged to `trained_models/<version>/exp_<id>/seed_<N>/results.json`.
6. **Aggregate**: `python -m compare --exp <id> --aggregate` prints mean ± std per metric
   across seeds and writes `trained_models/comparison_<id>.png`.
7. **Decide promotion** using the rule above.
8. **Record results** in `ROADMAP.md` under the experiment's heading: a one-row metrics
   table (mean ± std across seeds) for v1, FinRL-X, and the baseline. **Always include
   the BTC-stack number alongside USD-side metrics.** Note whether it was promoted, and
   for dead-ends include an explicit "DO NOT RETRY because …" block.
9. **If promoted**, add a row to `compare.py`'s `PROMOTED` list. Commit on `main` with a
   message like `exp 1.4 — promoted: <one-line result>`. **Never delete losing
   experiment dirs** — they are the journal.

### Quick commands

```bash
source .venv/bin/activate

# Baseline (always available — sanity check)
python -m finrl_v1.train && python -m finrl_v1.backtest
python -m finrl_x.train  && python -m finrl_x.backtest
python -m compare

# Per-experiment (after Experiment 0.2 lands the seed/exp flags)
python -m finrl_v1.train     --exp 1.3 --seed 0
python -m finrl_x.train      --exp 1.3 --seed 0
python -m finrl_v1.backtest  --exp 1.3 --seed 0
python -m finrl_x.backtest   --exp 1.3 --seed 0
python -m compare            --exp 1.3 --aggregate

# BTC-denominated cross-strategy view (quarterly buckets + chart)
python -m analyze_btc                  # both single-split and walk-forward
python -m analyze_btc --single-only    # 2025-02 → 2026-05
python -m analyze_btc --wf-only        # chained 2023 → 2026 OOS
```

### What NOT to do

- Don't tune hyperparameters before reward and action shape are right. Optuna sweeps in
  Phase 3 only — sweeping noise produces lookbacked-in winners.
- Don't add features (Phase 4) before the agent demonstrably uses the features it
  already has. If reward shaping doesn't move metrics, more features won't either.
- Don't compare against Buy & Hold alone. Add the Phase 5 benchmarks (50/50, vol-target,
  momentum) so we know what we're really fighting.
- Don't trust a single test split. Walk-forward (Experiment 0.3) before claiming any
  result is robust.
- Don't share env code across `finrl_v1` and `finrl_x` — copy-paste-modify is correct
  here. The point of the layout is independent evolution per architecture.

## Important Notes

- Observation normalization is now scale-invariant: cash and asset positions are expressed as fractions of capital, tech indicators are scaled by per-feature max-abs fit on the **training split** (passed to eval/backtest envs as `tech_scale`). Don't reintroduce hardcoded `2^-x` constants.
- v1's `action_norm_vector` is set so |action|=1 trades ~10% of initial capital per asset. FinRL-X has no per-asset trade cap — the policy can target any weight in the simplex.
- Transaction costs are 0.1% buy/sell (10 bps each side, 20 bps round-trip). Real BTC/ETH-direct round-trip is closer to 20–40 bps; bump for conservative results.
- Both envs are spot-only (no shorts). FinRL-X's softmax over a non-negative simplex enforces this naturally; v1 enforces it via `min(self.stocks[i], -scaled[i])` on the sell path.
- **Macro-stepping (`decision_freq`)**: both envs accept `decision_freq: int = 1`. When N>1, each `env.step` rebalances at the decision bar then holds the position for N-1 more daily bars before returning — reward is the realized N-day return. The env exposes `env.daily_values` (one entry per underlying daily bar) so backtest/Sharpe/MaxDD remain in daily resolution regardless of N. Backtest must pass `--decision-freq N` matching the value used at training time.

## Goal (current)

**Grow the BTC stack via swing-trading signal generation.** Two things to remember every time you propose an experiment:

1. **BTC is the numéraire.** A strategy that ends at < 1.0 BTC over its evaluation window is *strictly worse than HODL-BTC*. The headline metric is `final_BTC_equivalent = final_USD_equity / BTC_price[end]`, normalised so we start at 1.0. Always compute this alongside USD Sharpe/MaxDD. See `analyze_btc.py`.
2. **Signal, not autopilot.** A human reads the agent's output and acts. That means: low trade count, decisive cash/long flips, drawdowns a human can stomach holding through, interpretable timing. Continuous fine-grained rebalancing is *worse* than a sparser, more decisive policy even if the equity curves are similar — so favour experiments that reduce trade count / increase signal clarity over those that merely add return.

A win is "ended the period with more BTC than we started, while making few enough trades that a human could have executed them." Total USD return is a side-effect.
