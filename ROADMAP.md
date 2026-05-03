# Experiment Roadmap

Goal: maximize **risk-adjusted return per trade** on BTC/ETH. Three axes, all
weighted equally:

1. **Return** — total return, CAGR
2. **Risk** — max drawdown, downside deviation, Calmar
3. **Turnover** — fewer, more decisive trades beat noisy ones (lower fees, less
   slippage, more interpretable policies)

Baselines (test set Feb 2025 → Feb 2026, same data, same fees, same split):

| Strategy            | Return  | Sharpe | MaxDD   | Trades/yr* |
|---------------------|---------|--------|---------|------------|
| FinRL v1 (units)    | +24.03% | 0.80   | 36.93%  | TBD        |
| FinRL-X (weight)    | +17.92% | 0.92   | 10.78%  | TBD        |
| Buy & Hold          | −3.39%  | 0.15   | 57.16%  | 1          |

*Turnover counter not yet wired up — Experiment 0 fixes that. The numbers
above are from the original single seed and predate Phase 0 instrumentation;
keep them as a historical reference. Phase 0's multi-seed measurements
under 0.2 / 0.3 are now the authoritative noise/gap floors.*

---

## Current State

Phase 0 (Instrumentation) has landed across four branches:
`exp/0.1-trade-counting`, `exp/0.2-multi-seed`, `exp/0.3-walk-forward`,
`exp/0.4-dashboard`.

- **Trade-instrumentation (0.1)** — both envs now expose `trade_count`,
  `turnover`, `time_in_market` on the terminal info dict and as live
  attributes. A "trade" is any step whose largest |Δnotional| > 0.5% of
  pre-step equity. Backtests + `compare.py` print these columns.
- **Multi-seed harness (0.2)** — `train.py`/`backtest.py` accept
  `--seed`/`--exp`; `compare.py --aggregate` reports mean ± std and
  shaded equity bands. **Noise floor (3 seeds, single split):** v1
  return σ ≈ ±19.5pp; FinRL-X return σ ≈ ±2.6pp — see 0.2 table.
- **Walk-forward (0.3)** — `shared/walkforward.py` rolls 7 windows
  (2y train / 6mo test / 6mo step). Both scripts accept
  `--walkforward`. `compare.py --walkforward --exp <id>` aggregates
  chained OOS curves. **Walk-forward gap:** MaxDD ~13% → ~48% on both
  versions; FinRL-X return drops +2.02% → −4.25% and Sharpe 0.36 → 0.07.
  See 0.3 table.
- **Dashboard (0.4)** — `python -m report` writes [`report.md`](report.md)
  and `report.png` (one 4-panel row per experiment: equity ±1σ, underwater,
  weight track, rolling 90-day Sharpe). Runs in <5 s offline.

**Bars to clear for Phase 1+:**
- A v1 experiment must move return mean by **> 6pp** or Sharpe by **> 1.0**
  to escape the single-seed noise band measured in 0.2.
- A FinRL-X experiment must move return mean by **> 3pp** or Sharpe by
  **> 0.4** for the same reason.
- Phase 1 winners ultimately have to be confirmed on walk-forward; the
  single-split table is the cheap pre-screen.

**Proposed Phase 1 entry point:** **1.3 (turnover penalty).** Most direct
knob on the "fewer trades" goal — both architectures over-trade on the
single split (89 / 145 trades) and dramatically more on walk-forward
(240 / 515). A `−κ · |Δw|` (or `−κ · |action|`) reward term should drop
turnover ≥30% with negligible Sharpe impact at small κ; at large κ it
becomes a B&H-or-cash gate. Plot the Pareto frontier per the roadmap.

---

## Methodology

- **Apples-to-apples**: every experiment runs against both `finrl_v1` and
  `finrl_x` unless flagged "v1-only" or "X-only". Anything that helps only one
  framework is signal about which architecture to invest in long-term.
- **Single source of truth**: data, train/test split, fees, initial capital
  stay constant. Vary one thing per experiment.
- **Seeds**: run each experiment with at least 3 seeds. Report mean ± std on
  the metrics. A +2% mean return with ±5% std is noise.
- **Walk-forward** (after Experiment 1): the single train/test split is a
  weak signal. Move to walk-forward as soon as the eval harness is in place.
- **Promotion rule**: an experiment only "wins" if it improves at least two of
  {Sharpe, MaxDD, Trades/yr} without hurting the third by more than its noise
  band. Pure return wins are suspect.

Each experiment lives on a branch, ships with its config + results table in
this file, and gets a row in `compare.py` if promoted.

---

## Phase 0 — Instrumentation (do this first)

Without these, every later experiment is guessing.

### 0.1 — Trade counting & turnover metrics
Add `trades`, `turnover` (sum of |Δnotional|), and `time_in_market` to both
envs' `info` dict. Surface them in `backtest.py` and `compare.py`.
**Why first:** the whole roadmap is about "fewer/better trades" — we can't
optimize what we don't measure.
**Effort:** 1 hr.

### 0.2 — Multi-seed harness
Wrap `train.py` to accept `--seed` and log to `trained_models/<ver>/seed_<n>/`.
Add `compare.py --aggregate` to mean/std across seeds.
**Why:** any single-seed result on RL is a coin flip.
**Effort:** 2 hrs.

#### Noise floor (3 seeds, exp=baseline, single-split test 2025-02 → 2026-02)

| Strategy             | Return         | Sharpe       | MaxDD         | Trades        | Turnover ($)            | TimeInMkt     |
|----------------------|----------------|--------------|---------------|---------------|-------------------------|---------------|
| FinRL v1 (units)     | +3.42 ± 19.55% | 0.33 ± 1.15  | 12.95 ± 11.57%| 89.3 ± 69.8   | 1,924,661 ± 1,577,969   | 39.5 ± 27.0%  |
| FinRL-X (weight)     | +2.02 ± 2.62%  | 0.36 ± 0.33  | 12.48 ± 6.66% | 144.7 ± 84.5  | 9,931,013 ± 5,206,149   | 100.0 ± 0.0%  |
| Buy & Hold           | −3.39%         | 0.15         | 57.16%        | 1             | 1,000,000               | 100.0%        |

**Noise floor read:** v1 is wildly seed-dependent (return σ ≈ 20pp; one seed
holds cash, another over-trades). FinRL-X is far more stable (σ ≈ 2.6pp on
return, σ ≈ 0.33 on Sharpe) — the softmax + log-return reward damps single-
seed variance enough that small effects (1–2pp) should be readable. **Any v1
result must clear ~6pp on return / ~1.0 on Sharpe to be distinguishable from
seed noise; on FinRL-X the bar is ~3pp / ~0.4 Sharpe.**

### 0.3 — Walk-forward harness
`shared/walkforward.py` that splits data into rolling (train, val, test)
windows. Both train scripts accept `--window <n>` to train on window `n`.
Backtest concatenates per-window test segments.
**Why:** a single 2025-02 split tells us almost nothing about the regime
distribution we'd see in production.
**Effort:** 4 hrs.

#### Walk-forward gap (3 seeds, exp=wf-baseline, 7 windows × 6mo OOS chained 2023-01 → 2026-02; 30k timesteps per window)

| Strategy             | Return         | Sharpe       | MaxDD         | Trades        | Turnover ($)             | TimeInMkt     |
|----------------------|----------------|--------------|---------------|---------------|--------------------------|---------------|
| FinRL v1 (units)     | +34.09 ± 21.62%| 0.45 ± 0.18  | 48.39 ± 3.70% | 240.3 ± 60.7  | 7,346,806 ± 1,140,779    | 68.7 ± 12.3%  |
| FinRL-X (weight)     | −4.25 ± 4.50%  | 0.07 ± 0.04  | 48.19 ± 3.68% | 514.7 ± 98.0  | 23,255,280 ± 8,919,697   | 100.0 ± 0.0%  |
| Buy & Hold (chained) | +167.79%       | 1.03         | 55.55%        | 1             | 1,000,000                | 100.0%        |

**Gap vs single-split (0.2):**
- **MaxDD blows out**: v1 12.95% → 48.39% (+35pp), FinRL-X 12.48% → 48.19% (+36pp). The single split sat through one mild test regime; the chained 2023→2026 OOS includes the 2024 BTC drawdown and exposes the agents.
- **FinRL-X Sharpe collapses**: 0.36 → 0.07 (−0.29). On generalized data, the weight allocator no longer extracts signal — its return mean even goes negative (+2.02% → −4.25%).
- **v1 looks "better" on return** (+3.42% → +34.09%) but variance is huge and it loses badly to B&H (+167.79% chained). Walk-forward exposes that v1's gain comes from being long during 2023/2024 bull, not policy skill — note Sharpe 0.45 vs B&H 1.03.
- **Trades and turnover scale up roughly with the longer horizon** (5× more days OOS); per-day cadence is similar.

**Read:** Both architectures are over-fit to single-split benign regimes.
Future Phase 1+ wins must be measured on walk-forward OOS — single-split
gains under ~6pp on v1 / ~3pp on FinRL-X (per noise floor in 0.2) are
indistinguishable from seed luck. The first real bar to clear is "match
B&H Sharpe on walk-forward" before claiming generalization.

### 0.4 — Performance dashboard
One-shot `python -m report` that runs all promoted experiments across all
seeds, dumps a markdown table + multi-panel chart (equity curves, drawdown
underwater, weight/position over time, rolling Sharpe). Same script on every
branch. **Why:** experiment velocity. Time spent making charts by hand is
time not running experiments.
**Effort:** 3 hrs.

---

## Phase 1 — Reward shaping (cheapest wins, biggest leverage on Goal)

The reward function *is* the objective. Most "RL agents trade too much" bugs
are reward bugs.

### 1.1 — Differential Sharpe ratio reward (both frameworks)
Replace v1's linear PnL reward and FinRL-X's log return with the differential
Sharpe (Moody & Saffell, 1998): a recursive estimator that rewards consistent
returns and punishes volatility. Standard in quantitative RL.
**Hypothesis:** Sharpe ↑, MaxDD ↓, no return cost. Likely 1.0+ Sharpe on v1.
**Cost:** ~30 lines per env.

### 1.2 — Drawdown penalty (both)
Subtract `λ · max(0, current_drawdown − threshold)` from per-step reward.
Sweep `λ ∈ {0.5, 2.0, 10.0}` and `threshold ∈ {5%, 10%, 20%}`.
**Hypothesis:** v1's 37% drawdown becomes <20% with <2% return cost.
**Pairs well with 1.1.**

### 1.3 — Turnover penalty (both)
Add `−κ · |Δweight|` (FinRL-X) or `−κ · |action|` (v1) to per-step reward.
Sweep `κ ∈ {0, 0.001, 0.01, 0.1}`. Plot Pareto frontier
(return vs trades-per-year).
**Hypothesis:** picks a sweet spot at ~30–50% of baseline turnover with
<3% return loss. **Direct knob on the "least amount of trades" goal.**

### 1.4 — Sortino-style asymmetric reward (both)
Penalize downside variance only, leave upside alone:
`reward = log_return − β · max(0, −log_return)²`. Sweep `β ∈ {1, 5, 20}`.
**Hypothesis:** captures upside fully but trims left-tail like 1.2.

### 1.5 — Risk-adjusted episodic reward (v1)
v1's episodic return shaping (`gamma_return` then `episode_return` at done)
is brittle. Replace with a per-episode Sharpe or Calmar bonus delivered at
`done`. **v1-only** — FinRL-X doesn't need this.

---

## Phase 2 — Action-space changes (architectural, FinRL-X-flavored)

The point of FinRL-X is the action space. Lean into it.

### 2.1 — Discrete weight buckets (X-only)
Replace softmax over continuous logits with a Categorical over
`{0%, 25%, 50%, 75%, 100%}` BTC/ETH allocation. Use SB3 PPO with
`MultiDiscrete` action space.
**Hypothesis:** dramatic turnover reduction (only 5 possible target weights →
fewer rebalances), small return cost. Directly serves the "fewer trades"
goal. Possible Sharpe gain from less overfitting on the action head.

### 2.2 — Action smoothing / EMA target (X-only)
Apply EMA to the policy's target weights:
`w_executed = α · w_target + (1−α) · w_executed_prev`.
Sweep `α ∈ {0.1, 0.3, 0.5, 1.0}` (1.0 = current). Inference-time only,
no retraining needed for first cut. **Pareto experiment** for trades vs return.

### 2.3 — Hold-band / dead zone (both)
Don't rebalance if `|w_target − w_current| < ε`. Sweep `ε ∈ {1%, 5%, 10%}`.
**Hypothesis:** kills micro-trades that pay fees without changing exposure.
Massive turnover reduction with negligible return impact. Cheapest
experiment in this whole document — implement as a wrapper.

### 2.4 — Coarser action freq (both)
Step every 3/7/14 days instead of daily. Either skip trade days or aggregate
intermediate days into a single observation.
**Hypothesis:** pure win on turnover and fees. Open question whether the
agent loses signal — depends on whether the daily indicators contain useful
3+-day info.

### 2.5 — Long/cash-only constraint enforcement (v1)
v1 already clips shorts via `min(stocks, -scaled)` but the policy still wastes
capacity learning to output negative actions that get clipped. Add a hard
constraint on the policy or use `Box(low=0, high=1)` action space. **v1-only**
because FinRL-X already does this via softmax.

---

## Phase 3 — Algorithmic upgrades

PPO is fine but not magic. Try the actual SOTA for continuous control.

### 3.1 — SAC (both frameworks)
Soft Actor-Critic — typically dominant on continuous-action tasks. Drop-in
replacement for PPO in both `train.py`. Sample-efficient (off-policy), so
should learn faster on the ~1500-step training set.
**Hypothesis:** Sharpe gain on both, larger gain on v1 (PPO struggles with
v1's quantity action more than weight action).

### 3.2 — TD3 (both)
Twin-Delayed DDPG. Less Pareto-strong than SAC in 2024+ benchmarks but worth
a baseline.

### 3.3 — RecurrentPPO with LSTM policy (both)
Crypto regimes change; an LSTM gives the policy memory beyond the
single-step lookback. Use `sb3_contrib.RecurrentPPO`.
**Hypothesis:** wins on regime-shifted test windows in the walk-forward
harness. Probably loses on single-window test (overfits).

### 3.4 — Ensemble (both)
Train 5 PPO+SAC variants, ensemble target weights by mean (or
inverse-variance-weighted). Standard FinRL recipe.
**Hypothesis:** Sharpe up, drawdown down, training cost up 5×. Worth running
once at the end of Phase 3 to see how far we are from the noise floor.

### 3.5 — Hyperparameter sweep with Optuna (both)
`learning_rate`, `n_steps`, `gamma`, `clip_range`, `ent_coef` for PPO; the
SAC equivalents. 50-trial Bayesian sweep on the validation window.
**Why deliberately late:** sweeping before the reward and architecture are
right just chases noise.

---

## Phase 4 — Features

Same agent, more signal.

### 4.1 — Multi-timeframe indicators (both)
Add weekly versions of all indicators (RSI/MACD/Bollinger on 7-day resample).
Hypothesis: smoother signals → smoother policy → fewer trades.

### 4.2 — Realized & implied volatility (both)
Add 7/30-day realized vol, parkinson estimator. (Implied vol from Deribit
options if we want to spend the integration time.)
**Hypothesis:** lets the policy size down in high-vol regimes — drawdown win.

### 4.3 — Funding rates (both)
BTC perp − ETH perp funding rate from Binance/Bybit. Direct signal on
relative cost-of-carry. Free data via CCXT.
**Hypothesis:** strong signal for the BTC/ETH ratio specifically.

### 4.4 — On-chain features (both)
Glassnode/CoinMetrics: BTC/ETH flow imbalance, miner net position, exchange
reserves. Daily resolution matches our env.
**Hypothesis:** real edge but ~$50/mo data cost. Save for after Phase 1–3
have squeezed everything from price.

### 4.5 — Cross-asset (both)
SPY, DXY, gold, 10Y yield. Crypto is increasingly correlated to risk assets;
the policy should know whether we're in a risk-on or risk-off regime.

### 4.6 — Sentiment / news (both)
LLM-summarized headline sentiment. Match Phase 4.4 — costly, save for last.

---

## Phase 5 — Benchmarks beyond Buy & Hold

Beating Buy & Hold on a down-trending test window is a low bar. Add stronger
baselines so we know what we're really fighting.

### 5.1 — 50/50 rebalanced
Constant 50% BTC/ETH, 50% cash, rebalanced weekly. Beats buy & hold during
drawdowns "for free."

### 5.2 — Volatility-targeted exposure
Scale BTC/ETH allocation inversely to 30-day realized vol. Standard CTA
overlay; surprisingly hard to beat.

### 5.3 — Trend-following (1/3/12-month momentum)
The "ugly winner" of decades of backtests. If our RL agent doesn't beat a
3-line momentum rule on Sharpe, the experiment isn't working yet.

### 5.4 — Mean-variance optimal (Markowitz on rolling window)
Include for completeness. Single asset + cash makes this trivial but it's
free to compute.

---

## Phase 6 — Robustness & deployment readiness

Only meaningful after Phase 1–3 produce a candidate.

### 6.1 — Stress tests
Replay the policy through known crypto regimes: 2022 bear, 2020 COVID crash,
2017 mania top, 2018 capitulation. How does the agent behave when the
training distribution doesn't cover the regime?

### 6.2 — Slippage & fee sensitivity
Sweep round-trip fees from 10 bps to 60 bps. Identify the fee level where
the strategy stops winning. Real exchanges are 20–40 bps.

### 6.3 — Latency / next-bar execution
Currently we trade at the same close we observe. Rerun with execution at
next-day open. **Most strategies lose 30–50% of their edge here.**

### 6.4 — Position limits & risk overlay
Cap |Δweight| per step (e.g. 20%). Force max gross exposure. Force minimum
hold time. This is where FinRL-X's modular weight overlays earn their keep.

### 6.5 — Out-of-sample on ETH/USD or BTC/USD
Train on BTC/ETH, evaluate on ETH/USD with no retraining. Tests whether the
agent has learned anything generalizable or just memorized the BTC/ETH
relative-momentum quirks.

---

## Suggested execution order

| Sprint | Focus                          | Experiments                          | Days |
|--------|--------------------------------|--------------------------------------|------|
| 1      | Instrumentation                | 0.1 → 0.4                            | 2    |
| 2      | Reward shaping baseline        | 1.3 → 1.1 → 1.2 (turnover, then risk) | 3    |
| 3      | Action-space cheap wins        | 2.3 → 2.2 → 2.1                      | 3    |
| 4      | Algorithm                      | 3.1 (SAC) → 3.5 (Optuna on winner)   | 4    |
| 5      | Features                       | 4.1, 4.2, 4.3                        | 4    |
| 6      | Benchmarks + robustness        | 5.1–5.3, 6.1–6.3                     | 4    |

Most cheap turnover/risk wins land in Sprints 2–3. Don't reach for new
features (Sprint 5) before reward and action shape are right — the agent
can't use signal it isn't being asked to optimize for.
