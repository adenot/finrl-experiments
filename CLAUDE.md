# FinRL BTC/ETH Trading Project

## Purpose

Reinforcement learning for profitable BTC/ETH trading. This is a research project with the explicit goal of building agents that can trade profitably — not just a learning exercise.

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

- **Single pair**: BTC/ETH direct (not USD-denominated). The agent trades the BTC/ETH ratio.
- **Indicators**: MACD, Bollinger (upper/lower), RSI-30, CCI-30, DX-30, SMA-30, SMA-60 — computed via `stockstats`.
- **Train/test split**: Train through 2025-02-11 (1501 days), test from 2025-02-12 (374 days).
- **RL framework**: Stable-Baselines3. Current agent: PPO. SAC and A2C are drop-in replacements.

### v1 vs FinRL-X — what's actually different

| Dimension          | `finrl_v1` (CryptoEnv)                        | `finrl_x` (WeightCryptoEnv)                              |
|--------------------|------------------------------------------------|----------------------------------------------------------|
| Action semantics   | Quantity to buy/sell per asset (clipped)       | Raw scores → softmax (with implicit cash logit) → target weights |
| Step rule          | Apply trade, capped by cash/holdings           | Rebalance to target weights, fees on \|Δnotional\|       |
| Reward             | PnL × 2⁻¹⁶ (linear)                            | log(equity_t / equity_{t-1}) — compounding-natural       |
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

Both v1 and FinRL-X PPO baselines train and backtest end-to-end. Next priorities:

1. Run all three: `python -m finrl_v1.train && python -m finrl_x.train && python -m compare`
2. Try SAC (often better for continuous action spaces) — drop-in for PPO in either `train.py`
3. Reward shaping in v1: penalize drawdowns, reward Sharpe ratio (FinRL-X already uses log return, which is compounding-natural)
4. Add more features: funding rates, on-chain metrics, order book data
5. Walk-forward validation instead of single train/test split
6. Ensemble multiple algorithms

## Important Notes

- Observation normalization is now scale-invariant: cash and asset positions are expressed as fractions of capital, tech indicators are scaled by per-feature max-abs fit on the **training split** (passed to eval/backtest envs as `tech_scale`). Don't reintroduce hardcoded `2^-x` constants.
- v1's `action_norm_vector` is set so |action|=1 trades ~10% of initial capital per asset. FinRL-X has no per-asset trade cap — the policy can target any weight in the simplex.
- Transaction costs are 0.1% buy/sell (10 bps each side, 20 bps round-trip). Real BTC/ETH-direct round-trip is closer to 20–40 bps; bump for conservative results.
- Both envs are spot-only (no shorts). FinRL-X's softmax over a non-negative simplex enforces this naturally; v1 enforces it via `min(self.stocks[i], -scaled[i])` on the sell path.
