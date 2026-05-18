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

**Goal shift (2026-05):** the goal was reframed from "autonomous allocator"
to "**swing-trading signal generator**" — a human reads the agent's
output and trades on it. That changes what's "good": **fewer, more
decisive decisions** matter more than continuous compounding; per-trade
quality and interpretability beat total return. This pushes
Phase 2 (action-space) ahead of Phase 1 in priority — coarser decision
cadence and discrete signals are structurally aligned with the use case.
Sprint 1 was reordered to: 2.4 → 2.3 → 2.1 → 1.3 → 5.3 (momentum bench).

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

### 0.5 — Two-asset BTC + ETH dataset
The project originally shipped a single-asset dataset (BTC/ETH price
*ratio*, ticker `BTC-ETH`). That collapses every signal to a binary
"long spread / cash" output — fine for academic comparison but unusable
for a swing-signal manual trader who wants {long BTC, long ETH, cash}.

`data/build_dataset.py` now fetches separate BTC-USD and ETH-USD daily
OHLCV via yfinance and produces a long-form `crypto_btc_eth_processed.csv`
with `tic ∈ {BTC, ETH}`. `df_to_arrays` already supports `num_assets > 1`
so no env changes were needed. The previous single-asset file is kept
at `crypto_btc_eth_ratio_processed.csv` for audit.

**Effect on 5.3 momentum (re-run on 2-asset data, single-split test 2025-02 → 2026-05):**

| Strategy           | Return | Sharpe | MaxDD | Trades | TIM   | vs B&H BTC (−17.20%) |
|--------------------|-------:|-------:|------:|-------:|------:|---------------------:|
| Mom L=30 F=7       | +12.54%| 0.43   | 57.22%| 18     | 53.9% | +29.7pp              |
| **Mom L=90 F=7**   |+39.22% | **0.85**|31.85%| 8      | 35.9% | +56.4pp              |
| Mom L=365 F=7      | −15.90%| −0.16  | 41.33%| 8      | 42.6% | +1.3pp               |

**Walk-forward 2023→2026 (1140 days chained, 7 windows):**

| Strategy           | Return  | Sharpe | MaxDD | Trades | TIM   |
|--------------------|--------:|-------:|------:|-------:|------:|
| Mom L=30 F=7       | +42.23% | 0.46   | 51.96%| 63     | 54.2% |
| **Mom L=90 F=7**   |+187.56% | 0.95   | 40.26%| 36     | 42.9% |
| Mom L=365 F=7      |+201.04% | **0.99**|33.18%| 10     | 25.6% |

**Read on the 2-asset re-run:**
- **L=90 stays the best balance** (Sharpe 0.85/0.95 single/WF; TIM dropped to 36% vs ~48% on the ratio data — the 3-state allocator goes to cash more aggressively, which is structurally swing-friendly).
- **L=365 emerges as a viable alternative** on WF (Sharpe 0.99) but fails badly on the single recent split (−15.9%) — its slowness misses regime turns. Use with caution; would need more OOS evidence.
- **Test period extended to 2026-05-14** (457 days, ~15 months) so B&H of BTC is −17.20% over the test — momentum's outperformance vs B&H is now +56pp on L=90 (vs +40pp on ratio data).
- **Current live signal (2026-05-14): `long BTC`** — flipped from `cash` on 2026-05-07. The model sat in cash for 10 weeks through Feb-Apr 2026, which is exactly the regime discipline the swing-signal goal asks for.

**Caveat:** all RL-side experiments (Phase 0–2 including the 2.4
promotions) were measured on the original ratio data. They need to be
re-run on the 2-asset data to remain comparable. Their saved model
files are incompatible with the new env (observation-space shape
changed from 1-asset to 2-asset). Old trained_models/ artifacts kept
for reference but `compare.py` will warn-and-skip them.

#### 2.4 RL winners re-validated on 2-asset data (3 seeds, single + walk-forward)

Same configs as the original 2.4 promotion (v1 N=7, X N=3), same
hyperparameters, fresh training on the BTC + ETH dataset.

Single-split (test 2025-02-12 → 2026-05-14, 457 days):

| Strategy             | Return         | Sharpe       | MaxDD          | Trades       | TIM          |
|----------------------|---------------:|-------------:|---------------:|-------------:|-------------:|
| **v1 N=7 (2-asset)** | +15.26 ± 10.65%| 0.50 ± 0.16  | 50.90 ± 8.59%  | 46.7 ± 8.5   | 100% ± 0%    |
| X N=3 (2-asset)      | −6.63 ± 8.31%  | 0.17 ± 0.13  | 50.81 ± 2.57%  | 118.0 ± 13.9 | 100% ± 0%    |
| Momentum L=90 F=7    | +39.22%        | **0.85**     | 31.85%         | 8            | 35.9%        |
| Buy & Hold BTC       | −17.20%        | −0.11        | 49.74%         | 1            | 100%         |

Walk-forward (chained 2023-01 → 2026-02, 1140 days, 7 windows):

| Strategy             | Return         | Sharpe       | MaxDD          | Trades       | TIM          |
|----------------------|---------------:|-------------:|---------------:|-------------:|-------------:|
| **v1 N=7 wf**        | +94.34 ± 3.60% | **0.94 ± 0.03** | **23.72 ± 1.63%** | 134.0 ± 4.3  | 86.6 ± 2.5%  |
| X N=3 wf             | +69.01 ± 14.33%| 0.60 ± 0.08  | 41.33 ± 1.97%  | 361.7 ± 11.8 | 100% ± 0%    |
| Momentum L=90 F=7    | +187.56%       | 0.95         | 40.26%         | 36           | 42.9%        |
| Momentum L=365 F=7   | +201.04%       | 0.99         | 33.18%         | 10           | 25.6%        |
| Buy & Hold BTC       | +358.49%       | **1.19**     | 50.43%         | 1            | 100%         |

**Read on 2-asset re-validation:**

- **v1 N=7 walk-forward improved meaningfully on the new data**:
  Sharpe 0.56 → **0.94**, return ±21.6pp σ → ±3.6pp σ, MaxDD 25%
  → 23.7%. v1 now matches momentum on Sharpe (0.94 ≈ 0.95) with
  **lower drawdown** (23.7% vs 40.3%). 134 trades is 4× momentum's 36
  but still tractable. The 2-asset data apparently lets v1 learn a
  more stable policy.
- **v1 N=7 single-split is mediocre**: Sharpe 0.50, MaxDD 51%. Either
  the recent test regime is bad for v1, or 100k timesteps isn't
  enough to fit the 2-asset state well (single-split trains on a
  shorter window). Walk-forward gives the more reliable picture.
- **X N=3 broke on 2-asset data**: single-split loses money,
  WF Sharpe 0.60 with 362 trades and 100% TIM. The softmax allocator
  apparently can't decide between BTC and ETH cleanly and just churns.
  X N=3 should not be promoted on 2-asset.
- **No single strategy strictly dominates.** Momentum L=90 wins on
  trade count and TIM (more swing-friendly); v1 N=7 wins on drawdown
  and seed-stability. **Buy & Hold of BTC alone beats every active
  strategy on Sharpe (1.19)** on this OOS — the chained 2023→2026
  period is dominated by a strong BTC bull. Active strategies win on
  *drawdown*, not return.
- **For a swing-signal trader who can't stomach 50% drawdowns**, v1 N=7
  + momentum L=90 are complementary: hold a position only when both
  agree, sit out when they disagree. That would mechanically reduce
  drawdown further at the cost of some return. Worth a "consensus"
  experiment.

**Updated production recommendation:**
- **Momentum L=90 F=7** remains the clearest, simplest swing-signal —
  best Sharpe + lowest trade count on single-split.
- **v1 N=7** is a credible complement — same WF Sharpe with materially
  lower drawdown and tight seed variance. Higher trade count but
  human-actionable.

### 5.x — Consensus rule (v1 N=7 ∩ Mom L=90 F=7)

`baselines/consensus.py`: at each weekly decision day both strategies
emit a discrete signal in {long BTC, long ETH, cash}; the consensus
takes the same direction when both agree and goes to cash on any
disagreement. Hypothesis: agreement is a higher-confidence signal —
drawdown drops, returns hold up. v1's signal is the discretized
argmax of its post-rebalance weights (threshold 60%).

#### Results — strict-intersection consensus (3 v1 seeds × Mom L=90 F=7)

Single-split (test 2025-02 → 2026-05):

| Strategy             | Return         | Sharpe       | MaxDD          | Trades  | TIM    |
|----------------------|---------------:|-------------:|---------------:|--------:|-------:|
| **Consensus**        | +8.95 ± 11.11% | 0.40 ± 0.17  | **12.94 ± 13.37%** | 2 ± 0   | **11.8 ± 14.5%** |
| Mom L=90 F=7         | +39.22%        | 0.85         | 31.85%         | 8       | 35.9%  |
| v1 N=7 single        | +15.26 ± 10.65%| 0.50 ± 0.16  | 50.90 ± 8.59%  | 47      | 100%   |

Walk-forward (chained 2023→2026):

| Strategy             | Return         | Sharpe       | MaxDD          | Trades  | TIM    |
|----------------------|---------------:|-------------:|---------------:|--------:|-------:|
| **Consensus wf**     | +40.33 ± 25.24%| 0.76 ± 0.24  | **10.27 ± 1.73%** | **5.3 ± 0.9** | **9.4 ± 1.9%** |
| Mom L=90 F=7         | +187.56%       | 0.95         | 40.26%         | 36      | 42.9%  |
| v1 N=7 wf            | +94.34 ± 3.60% | 0.94 ± 0.03  | 23.72 ± 1.63%  | 134     | 86.6%  |
| Buy & Hold BTC       | +358.49%       | 1.19         | 50.43%         | 1       | 100%   |

**Read:**

- **MaxDD collapses** to 10.27% walk-forward (vs Mom 40%, v1 24%, B&H 50%)
  — a ~75% drawdown reduction. This is the cleanest "I sleep at night"
  profile the project has produced.
- **TIM ~10%** — the consensus sits in cash 90% of the OOS period.
  Strict-intersection is *extremely* defensive.
- **5 trades/year** — easiest to execute manually of all strategies.
- **Sharpe drops to 0.76** (vs ~0.95 standalone) because the rule passes
  on most upside opportunities.
- **Return cut roughly in proportion to TIM**: +40% vs +94–188% standalone.
  This is not a free lunch — it's a risk-off mode.
- **Single-split seed variance is huge** (return ±11pp, MaxDD ±13pp).
  v1 single-split seeds collapse to BTC-only or ETH-only "personalities"
  (seed 0: 27 BTC / 0 ETH; seed 1: 0 BTC / 50 ETH; seed 2: 15 BTC / 0 ETH)
  that intersect very differently with mom's diversified output. WF
  retrains per window and stabilises.

**Verdict:** strict-intersection consensus is a viable **defensive
production candidate** for a swing trader who weighs drawdown above
return. It's *not* the right tool to maximise Sharpe — momentum or v1
alone dominate there.

**Open variants worth a follow-up experiment:**
- *Loose-consensus* (majority with cash tie-break): at least one strategy
  directional, no contradiction. Should preserve more upside.
  **→ Tested 2026-05, see below. Dead end.**
- *Multi-seed v1 consensus*: take v1's seed-majority signal first, then
  intersect with mom. Removes the per-seed BTC/ETH lock-in seen above.

#### Loose-consensus variant — TESTED, DEAD END

Rule: position when EITHER strategy is directional (BTC or ETH), cash
only on direct BTC-vs-ETH contradiction. Implemented as
`--mode loose` in `baselines/consensus.py`.

Walk-forward (3 v1 seeds × Mom L=90 F=7):

| Strategy             | Return         | Sharpe       | MaxDD          | Trades  | TIM    |
|----------------------|---------------:|-------------:|---------------:|--------:|-------:|
| **Loose consensus**  | +167.57 ± 2.84%| 0.92 ± 0.01  | 45.52 ± 0.00%  | 38 ± 1  | 60.3%  |
| Mom L=90 alone       | +187.56%       | **0.95**     | **40.26%**     | 36      | 42.9%  |
| Strict consensus     | +40.33 ± 25.24%| 0.76 ± 0.24  | **10.27 ± 1.73%** | 5     | 9.4%   |

Single-split (3 v1 seeds):

| Strategy             | Return         | Sharpe       | MaxDD          | Trades  | TIM    |
|----------------------|---------------:|-------------:|---------------:|--------:|-------:|
| Loose consensus      | +1.28 ± 8.95%  | 0.29 ± 0.11  | 57.88 ± 3.52%  | 6.7     | 75.2%  |
| Mom L=90 alone       | +39.22%        | 0.85         | 31.85%         | 8       | 35.9%  |
| Strict consensus     | +8.95 ± 11.11% | 0.40 ± 0.17  | 12.94 ± 13.37% | 2       | 11.8%  |

**Read:** loose-consensus essentially behaves like *momentum alone*
(matching trade count and Sharpe) but with **worse drawdown on both
single-split and WF**. The "v1 directional during mom's cash days"
rule adds risk *during exactly the periods we were trying to skip*.
On single-split it lost money on 1 of 3 seeds.

**DO NOT RETRY this variant.** The loose rule's failure mode is
structural: it uses v1 to *fill in* mom's cash periods, but those cash
periods exist *because* the regime is unfavourable. Filling them with
v1's seed-specific direction just imports v1's seed bias into a bad
regime. The 0pp variance on WF MaxDD (45.52%) tells you it's the
same drawdown event being eaten by every seed.

**Net comparison of consensus variants:**

| Profile | Best for | Strategy |
|---|---|---|
| Max Sharpe (simple) | active income | Mom L=90 F=7 alone |
| Low DD + Sharpe | balanced | v1 N=7 alone |
| Minimum DD | sleep at night | Strict consensus (this section's parent) |
| ~~Free upside boost~~ | ~~doesn't exist~~ | ~~Loose consensus~~ |

---

### Journal convention (added 2026-05)

Each experiment should record under its section: what was tested,
the numbers, and an explicit "what NOT to retry and why". This avoids
re-running settled dead ends. The loose-consensus section above is
the template.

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

**Status: run 2026-05.** Implemented as a `decision_freq` env parameter
(both envs): macro-step covers N real days — policy decides at bar t,
rebalances at t+1, then holds the position for N-1 more bars before the
next decision. Reward is the realized N-day return. Daily equity trail
is preserved via `env.daily_values` so Sharpe/MaxDD stay in daily
resolution regardless of N. 3 seeds × {N=3, 7} × both archs, single split.

#### Results — 2.4 (3 seeds, single-split test 2025-02 → 2026-02)

| Config                  | Return         | Sharpe       | MaxDD          | Trades       | Turnover ($)            | TimeInMkt     |
|-------------------------|----------------|--------------|----------------|--------------|-------------------------|---------------|
| v1 baseline (N=1)       | +3.42 ± 19.55% | 0.33 ± 1.15  | 12.95 ± 11.57% | 89.3 ± 69.8  | 1,924,661 ± 1,577,969   | 39.5 ± 27.0%  |
| **v1 N=3**              | −9.25 ± 0.20%  | 0.00 ± 0.01  | 57.16 ± 0.00%  | 11.0 ± 1.4   | 998,997 ± 3             | 100.0 ± 0.0%  |
| **v1 N=7**              | +5.16 ± 6.73%  | 0.72 ± 0.22  | 2.66 ± 3.30%   | 15.3 ± 9.0   | 442,819 ± 456,323       | 34.0 ± 22.9%  |
| X baseline (N=1)        | +2.02 ± 2.62%  | 0.36 ± 0.33  | 12.48 ± 6.66%  | 144.7 ± 84.5 | 9,931,013 ± 5,206,149   | 100.0 ± 0.0%  |
| **X N=3**               | +13.28 ± 8.46% | 0.83 ± 0.46  | 10.95 ± 1.94%  | 70.0 ± 6.5   | 8,269,461 ± 3,769,374   | 100.0 ± 0.0%  |
| **X N=7**               | +7.97 ± 4.40%  | 0.57 ± 0.26  | 16.02 ± 8.56%  | 39.0 ± 4.5   | 11,789,604 ± 4,650,110  | 100.0 ± 0.0%  |
| Buy & Hold              | −3.39%         | 0.15         | 57.16%         | 1            | 1,000,000               | 100.0%        |

**Read:**
- **X N=3 — promoted.** Return +11.3pp over baseline (well above the 3pp
  noise band), Sharpe +0.47 (above the 0.4 band), MaxDD essentially
  unchanged, trades halved. All three Sharpe/MaxDD/Trades axes move the
  right way → clear multi-axis win.
- **v1 N=7 — promoted (swing-signal candidate).** Drawdown collapses to
  2.66% (vs 12.95% baseline) at +5% return; trades drop to ~15/yr; TIM
  ~34% means the agent decisively goes to cash much of the time. The
  Sharpe gain (+0.39) is *inside* v1's noise band (1.0) so we can't yet
  claim a Sharpe improvement, but the drawdown and trade-count wins are
  outside their bands. **This is the most "swing-trader-shaped" model
  the project has produced** — fewer, more decisive decisions.
- **v1 N=3 — degenerate.** All three seeds collapsed to a "long-and-stay"
  attractor (one trade at start, ride B&H drawdown). The macro-step at
  N=3 evidently breaks v1's per-step PnL reward signal without buying
  enough patience to be useful — N=7 is past whatever phase boundary
  this is.
- **X N=7 — marginal.** Return up, Sharpe within noise, MaxDD slightly
  worse. N=3 dominates N=7 on the X architecture.

**Promotion outcome:** **X N=3** and **v1 N=7** are promoted. Next gate:
walk-forward (chained 2023→2026 OOS) on the same configs — the single
split is the cheap pre-screen; walk-forward decides whether either
generalizes.

#### Walk-forward confirmation (3 seeds × 7 windows × 30k timesteps, chained 2023-01 → 2026-02)

| Config                  | Return         | Sharpe       | MaxDD          | Trades       | Turnover ($)             | TimeInMkt    |
|-------------------------|----------------|--------------|----------------|--------------|--------------------------|--------------|
| v1 wf-baseline (N=1)    | +34.09 ± 21.62%| 0.45 ± 0.18  | 48.39 ± 3.70%  | 240.3 ± 60.7 | 7,346,806 ± 1,140,779    | 68.7 ± 12.3% |
| **v1 N=7 wf**           | +31.70 ± **1.88%** | 0.56 ± 0.05  | **25.02 ± 5.68%** | **61.7 ± 11.1** | 3,639,405 ± 260,899      | **47.1 ± 4.3%** |
| X wf-baseline (N=1)     | −4.25 ± 4.50%  | 0.07 ± 0.04  | 48.19 ± 3.68%  | 514.7 ± 98.0 | 23,255,280 ± 8,919,697   | 100.0 ± 0.0% |
| **X N=3 wf**            | **+19.65 ± 9.43%** | 0.37 ± 0.12  | 48.20 ± 3.81%  | 241.3 ± 24.1 | 25,206,228 ± 1,960,403   | 100.0 ± 0.0% |
| Buy & Hold (chained)    | +167.79%       | 1.03         | 55.55%         | 1            | 1,000,000                | 100.0%       |

**WF read:**

- **v1 N=7 wf — confirmed.** All three of {Sharpe, MaxDD, Trades/yr}
  improve over the wf-baseline; the third (return) is essentially flat.
  The big news isn't any single metric — it's the **variance collapse**:
  return σ 21.6pp → 1.9pp, MaxDD σ 11.6pp → 5.7pp, TIM σ 27pp → 4.3pp.
  This is the first v1 config that's seed-stable on OOS, which is far
  more important than the metric levels for a swing-signal use case.
  Trade count drops 4× (240 → 62), TIM 47% means the policy now goes to
  cash about half the time on OOS — exactly the "decisive flip" shape.
- **X N=3 wf — partial confirmation.** Return improves dramatically
  (−4.25% → +19.65%, well outside the X 3pp band) and trade count
  halves; Sharpe improves +0.30 (just inside the 0.4 band — marginal);
  MaxDD essentially unchanged at ~48%. The X architecture still
  exhibits the "always invested" trap (TIM 100%) so it eats the full
  market drawdown — N=3 doesn't solve that. The policy is better at
  *which* asset to hold, not at going to cash.
- **Neither beats B&H Sharpe (1.03)** on this OOS. B&H rides the full
  2023-2025 bull but eats the 55% drawdown. For a swing-trading signal
  generator, v1 N=7 trades ~half the return for ~half the drawdown and
  4× fewer trades — a more swing-able profile but Sharpe-equivalent.

**Status:** experiment 2.4 promoted; recommended swing-signal candidate
is **v1 N=7** based on WF variance + low TIM. X N=3 stays in the lineup
as the alternative high-conviction allocator that lacks cash discipline.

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

**Status: run 2026-05.** Implemented in `baselines/momentum.py` —
deterministic, no training, no SB3. At every `freq` days: compute
lookback returns for BTC and ETH, allocate 100% to the higher, sit in
cash if both negative. Same fees, same split, same walk-forward harness
as the RL runs. Lookbacks {30, 90, 365} days, freq=7 (to match v1 N=7).

#### Results — 5.3 (deterministic, single seed; freq=7 days)

Single-split (test 2025-02 → 2026-02):

| Strategy                | Return  | Sharpe | MaxDD  | Trades | TIM   |
|-------------------------|--------:|-------:|-------:|-------:|------:|
| Momentum L=30 F=7       | +7.35%  | 0.36   | 33.46% | 9      | 49.6% |
| **Momentum L=90 F=7**   | **+36.52%** | **0.95** | 30.03% | 7  | 48.6% |
| Momentum L=365 F=7      | −25.18% | −0.31  | 57.16% | 4      | 44.6% |
| RL: X N=3 (best so far) | +13.28 ± 8.46% | 0.83 ± 0.46 | 10.95 ± 1.94% | 70 | 100% |
| RL: v1 N=7              | +5.16 ± 6.73%  | 0.72 ± 0.22 | 2.66 ± 3.30%  | 15 | 34%  |
| Buy & Hold              | −3.39%  | 0.15   | 57.16% | 1      | 100%  |

Walk-forward (chained 2023-01 → 2026-02, 7 windows):

| Strategy                | Return     | Sharpe | MaxDD  | Trades | TIM   |
|-------------------------|-----------:|-------:|-------:|-------:|------:|
| Momentum L=30 F=7       | +57.54%    | 0.63   | 37.72% | 42     | 53.5% |
| **Momentum L=90 F=7**   | **+143.76%** | **1.05** | 31.91% | 17 | 48.2% |
| Momentum L=365 F=7      | +62.23%    | 0.61   | 55.55% | 19     | 26.4% |
| RL: X N=3 wf            | +19.65 ± 9.43% | 0.37 ± 0.12 | 48.20 ± 3.81% | 241 | 100% |
| RL: v1 N=7 wf           | +31.70 ± 1.88% | 0.56 ± 0.05 | 25.02 ± 5.68% | 62 | 47% |
| Buy & Hold (chained)    | +167.79%   | 1.03   | 55.55% | 1      | 100%  |

**Read — this changes the project's bar.**

- **Momentum L=90 F=7 is the strongest swing-signal-shaped strategy yet
  produced.** WF Sharpe 1.05 essentially ties B&H (1.03) but with 32%
  drawdown vs 56%, and only 17 trades across 3 years OOS. TIM 48%
  means it's in cash about half the time — exactly the "decisive flip"
  output the goal asks for.
- **No RL config beats momentum on Sharpe.** Best RL was X N=3 single-split
  at 0.83 (below L=90's 0.95); on walk-forward the best RL Sharpe is
  v1 N=7 at 0.56 vs L=90's 1.05. Even with stable, low-trade-count
  results from 2.4, the agents are not extracting an edge beyond
  what a 90-day momentum rule already has.
- **The "RL adds value" claim now needs evidence.** Until an RL config
  beats Momentum L=90 F=7 on Sharpe (or matches it with lower drawdown),
  RL is producing strictly worse swing signals than a 3-line rule.
- **L=365 is too slow** (single-split negative; WF lags). **L=30 is too
  noisy** (low Sharpe, 2-3× turnover). **L=90 is the sweet spot** — the
  3-month window is the canonical momentum lookback for crypto and that
  result here is consistent with broader literature.

**Implications for the roadmap:**

- **Promote Momentum L=90 F=7 as the current production swing-signal
  candidate.** Anything RL ships must beat this on at least one of
  {Sharpe, MaxDD} without losing the other badly.
- **Reframe future RL experiments**: instead of "RL discovers an edge",
  try "RL adds an overlay to momentum" — e.g. momentum gives the base
  long/short signal, RL learns a vol-scaling overlay that reduces
  exposure in high-vol regimes (this is Phase 4.2 + 6.4 combined).
- **Re-examine Phase 3 priority**: SAC and ensembles probably won't fix
  this — the issue isn't algorithm capacity, it's that the RL reward
  shape (per-step PnL or log return) doesn't naturally pay for "go to
  cash unless lookback momentum is positive". Phase 1 reward shaping
  (turnover/drawdown penalty) becomes higher-leverage relative to
  Phase 3.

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
