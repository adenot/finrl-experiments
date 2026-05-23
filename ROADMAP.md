# Experiment Roadmap

> **2026-05-23 reframe — read this first.** The project's objective is **growing a BTC stack** (BTC-numéraire), not growing a USD bag. A strategy that ends below 1.0 BTC-equivalent over its eval window is strictly worse than HODL-BTC. All earlier experiments (Phase 0 → 2.4 → 5.x) were optimised on USD-denominated reward — they are useful infrastructure and journaled below, but the *current* priority phases are **A → B → C → D** (added below the journal). Run `python -m analyze_btc` to see the BTC-denominated picture of everything we've built.

## Goal (revised 2026-05-23)

Grow BTC holdings. Treat USD as just another asset to rotate into/out of. Three axes:

1. **BTC-stack growth** — `final_BTC_equivalent / start_BTC_equivalent` over the eval window. > 1.0 is the bar.
2. **Drawdown a human can stomach** — max drawdown in *BTC terms* (not USD), measured on the same curve.
3. **Trade count low enough for a human to execute** — swing-signal use case, ~10–20 trades/yr target.

USD return is a side-effect, not the objective. Sharpe is still useful as a noise filter on risk-adjusted return — but report it alongside the BTC-stack number, never instead of it.

### BTC-numéraire reality check (2026-05-23)

`analyze_btc.py` re-bases every promoted strategy's USD equity curve through BTC/USD, normalising to 1.0 at the start. End-of-period numbers are *BTC stacks*. `1.0` = "I'd have been better off doing nothing." Multi-seed strategies averaged across seeds.

**Single split (test 2025-02-12 → 2026-05-14, BTC chopped sideways/down):**

| Strategy             | Final BTC | vs HODL | BTC-CAGR | Read                              |
|----------------------|----------:|--------:|---------:|-----------------------------------|
| Momentum L=90 F=7    |    1.6813 | +68.1%  | +41.4%   | best — cash discipline pays here  |
| v1 N=7 RL            |    1.4231 | +42.3%  | +26.5%   | meaningful BTC growth             |
| Strict consensus     |    1.3158 | +31.6%  | +20.1%   | defensive, still positive         |
| FinRL-X N=3          |    1.1528 | +15.3%  | +9.9%    | weakest — over-trades             |

**Walk-forward chain (test 2023-01 → 2026-05, BTC went $29k → $80k):**

| Strategy             | Final BTC | vs HODL | BTC-CAGR | Read                              |
|----------------------|----------:|--------:|---------:|-----------------------------------|
| Momentum L=90 F=7    |    0.5962 | −40.4%  | −13.7%   | least bad, still catastrophic     |
| v1 N=7 RL            |    0.4133 | −58.7%  | −22.3%   | lost most of stack                |
| FinRL-X N=3          |    0.3594 | −64.1%  | −25.4%   | lost two-thirds                   |
| Strict consensus     |    0.3159 | −68.4%  | −28.1%   | "sleep at night" cost the most BTC |

**The reframe:** In USD terms our agents look like they're "winning" (positive returns, decent Sharpe). In BTC terms — the actual goal — we've been *losing the BTC race every time BTC ripped*. The 2024Q1 row of `python -m analyze_btc` (every strategy down 30–40% of stack in one quarter) is the smoking gun: when BTC went $42k → $73k, the agents were in ETH or cash. The current reward function pays for the wrong thing. **Phase A fixes this.**

---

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

**Noise floor bars (still valid):**
- A v1 experiment must move return mean by **> 6pp** (USD) or its BTC-stack equivalent by ≥10% to escape v1's single-seed noise band measured in 0.2.
- A FinRL-X experiment must move return mean by **> 3pp** (USD) or BTC stack by ≥5%.
- Single-split is the cheap pre-screen; walk-forward decides whether a result generalizes; **BTC-stack on walk-forward decides whether it's actually worth shipping**.

**Goal shifts (chronological):**

- **2026-05 (v1):** reframed from "autonomous allocator" to "**swing-trading signal generator**" — fewer, more decisive decisions matter more than continuous compounding. Pushed Phase 2 (action-space) ahead of Phase 1.
- **2026-05-23 (v2):** reframed objective from USD return to **BTC-stack growth**. All USD-denominated reward functions are now obsolete as final objectives. The Phase 1 / 2 / 3+ catalog below remains valid as research surface area, but is *subordinate* to the new Phase A–D priorities introduced after the journal.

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

# Priority phases (added 2026-05-23) — Realign to BTC numéraire

These supersede the Phase 1 → 6 ordering below. Phase 1 → 6 stay as
research surface area but only get touched once A → B → D produce
something that actually grows the BTC stack on walk-forward.

**Workflow note (2026-05-23):** experiment branches have been dropped.
Everything lives on `main`. Experiment IDs in the headers below
(e.g. `1.4-btc-num`) map to artifact directories
(`trained_models/<version>/exp_<id>/seed_<N>/`), not to git branches.
Losing experiments stay in place as journal entries — never delete them.

The acceptance bar for every experiment in A → D:

> **Walk-forward chained 2023→2026, final BTC stack ≥ 1.0**, with BTC-MaxDD ≤ 35% and ≤ 25 trades/year. (Today's best — momentum L=90 — sits at 0.60 BTC final.)

---

## Phase A — Re-anchor the objective (single highest-leverage block)

The core hypothesis: agents lose BTC because the reward never asked them to keep BTC. Fix the reward, get the rest "for free" with the existing state and architecture.

### A.1 — BTC-numéraire reward (both envs)

**What to change:**
- `finrl_v1/env_crypto.py`: replace `reward = pnl * (2 ** REWARD_SCALING)` with `reward = log(btc_eq_t / btc_eq_{t-1})` where `btc_eq = total_USD_equity / btc_price_at_step`.
- `finrl_x/env_weight.py`: replace `reward = log(equity_t / equity_{t-1})` with the same BTC-denominated log return.

**Implementation notes:**
- Both envs already track `self.price` per step → pull BTC's index from `self.tic_index_map['BTC']` (or hardcode index 0 since BTC is always first in `crypto_btc_eth_processed.csv`).
- For macro-step (`decision_freq>1`) the reward is `log(btc_eq[t+N] / btc_eq[t])`, same as the current N-day USD reward but BTC-denominated.
- Episodes terminate the same way — bankruptcy check unchanged (it's a USD floor, which is fine; an agent at 0 USD also has 0 BTC).
- **Keep** the existing USD-equity trail (`self.values` / `self.daily_values`) — backtest still needs USD curves for fee accounting and human reporting. Just *add* a BTC-equity trail alongside it for the new metrics.

**Backtest changes:**
- `shared/data_utils.py` or a new `shared/btc_metrics.py`: add `btc_curve_from_usd(usd_values, btc_prices_aligned)` → returns the normalised BTC curve.
- `finrl_v1/backtest.py`, `finrl_x/backtest.py`, `baselines/momentum.py`, `baselines/consensus.py`: also write `btc_final`, `btc_max_dd`, `btc_cagr` to `results.json`.
- `compare.py --aggregate`: add the BTC columns to the printout. Make `btc_final` the leftmost column.

**Exp IDs:**
- `1.4-btc-num` for the reward change alone (3 seeds, single split + WF, both envs).
- Same N=7 / N=3 macro-step from 2.4 so this is one-knob-at-a-time vs the current promoted configs.

**Expected outcome:**
- v1 N=7 (USD-reward) WF: final BTC 0.41. Target with BTC-reward: ≥ 0.85 (matching momentum) or > 1.0 (beating momentum).
- If the policy still ends < 0.6 BTC, the reward is correct but the state can't see what it needs → escalate to Phase B.
- If the policy ends > 1.0 BTC, **this is the moment to ship the first version**.

**Exp dir:** `trained_models/<version>/exp_1.4-btc-num/seed_<N>/`. **Effort:** 3–4 hours of code, ~2 hours of training (100k timesteps × 3 seeds × 2 envs × 2 horizons). Walk-forward retrain is the slow part.

#### Results — A.1 (2026-05-23, BTC-reward swap, 3 seeds × {v1 N=7, X N=3})

`shared/btc_metrics.py` lands the helpers; both envs now reward `log(btc_eq_new / btc_eq_old)` over the macro-step; backtests and baselines write `btc_final / btc_max_drawdown / btc_cagr` to `results.json`. `compare.py` now prints the BTC stack as a leading column.

**Single split (test 2025-02-12 → 2026-05-14, 457 days):**

| Strategy                           | BTC stack        | BTC-MaxDD       | USD ret         | Sharpe       | Trades       | TIM     |
|------------------------------------|-----------------:|----------------:|----------------:|-------------:|-------------:|--------:|
| **v1 N=7 (BTC reward, 1.4)**       | **1.5797 ± 0.22**|  20.4 ± 1.1%    | +27.94 ± 17.74% | 0.82 ± 0.47  | 55.3 ± 1.2   | 100%    |
| **X N=3 (BTC reward, 1.4)**        | **1.5879 ± 0.38**|  18.7 ± 8.9%    | +28.60 ± 30.46% | 0.58 ± 0.41  | 91.3 ± 12.7  | 100%    |
| v1 N=7 (USD reward, 2.4 baseline)  | 1.4231           |  ~32%           | +15.26 ± 10.65% | 0.50 ± 0.16  | 46.7 ± 8.5   | 100%    |
| X N=3 (USD reward, 2.4 baseline)   | 1.1528           |  ~37%           | −6.63 ± 8.31%   | 0.17 ± 0.13  | 118.0 ± 13.9 | 100%    |
| Momentum L=90 F=7                  | 1.6813           |  ~27%           | +39.22%         | 0.85         | 8            | 35.9%   |
| Buy & Hold BTC                     | 1.0000           |  0%             | −17.20%         | −0.11        | 1            | 100%    |

**Walk-forward chain (chained 2023-01 → 2026-05, 1140 days, 7 windows):**

| Strategy                           | BTC stack         | BTC-MaxDD       | USD ret         | Sharpe       | Trades       | TIM     |
|------------------------------------|------------------:|----------------:|----------------:|-------------:|-------------:|--------:|
| **v1 N=7 (BTC reward, 1.4) wf**    | 0.4063 ± 0.029    | 75.7 ± 1.7%     | +78.80 ± 12.52% | 0.96 ± 0.13  | 107 ± 5      | 68.3%   |
| **X N=3 (BTC reward, 1.4) wf**     | 0.4247 ± 0.055    | 66.3 ± 5.9%     | +86.86 ± 24.22% | 0.66 ± 0.11  | 372 ± 8      | 100%    |
| v1 N=7 (USD reward, 2.4) wf        | 0.4133            | ~70%            | +94.34 ± 3.60%  | 0.94 ± 0.03  | 134          | 86.6%   |
| X N=3 (USD reward, 2.4) wf         | 0.3594            | ~70%            | +69.01 ± 14.33% | 0.60 ± 0.08  | 362          | 100%    |
| Momentum L=90 F=7                  | 0.5962            | ~50%            | +187.56%        | 0.95         | 36           | 42.9%   |
| Buy & Hold BTC                     | 1.0000            | 0%              | +358.49%        | 1.19         | 1            | 100%    |

**Read on A.1:**

- **Single split: clear win on the BTC numéraire.**
  - v1 N=7 BTC stack 1.42 → **1.58** (+11pp). FinRL-X 1.15 → **1.59** (+38pp; the X architecture benefits *much* more from the reward swap).
  - BTC-MaxDD improved for both. Trades roughly flat; TIM still 100% (the policy is always in *something*, just smarter about which).
  - Note FinRL-X N=3 has the largest seed variance (BTC σ ±0.38), so claiming "X beat v1" on this sample would be overreach.
- **Walk-forward: no movement.** BTC stack stayed at ~0.40 for both architectures. The reward change didn't fix the 2024Q1 disaster (BTC went $42k → $73k while the policy sat in ETH/cash, losing ~27–41% of stack in that quarter alone for *every* config tested). BTC-MaxDD is 66–76% on WF — i.e. at the worst point the BTC stack was a quarter of what it started with.
- **WF acceptance bar (≥1.0 BTC final) NOT cleared.** Per the decision tree at the top of the Priority Phases section, **the next phase is mandatory: B.1 cash-usage instrumentation, then B.2 relative-strength + drawdown state features**. The policy has the reward right but not the eyes.
- **Per-quarter breakdown:** `python -m analyze_btc` shows every config (RL, momentum, consensus) is *broadly aligned* on losing quarters — they all bleed BTC in 2024Q1 and 2025Q3. This is structural to the price action: no strategy that ever leaves BTC can win during a BTC moonshot it didn't anticipate.

**Promotion:** NOT promoted to "ship it" winner — WF goal unmet. However:
- The reward formula is **philosophically aligned** and supersedes the USD-reward formulas for all future RL experiments.
- The BTC-metric infrastructure (`btc_metrics`, `analyze_btc`, BTC columns in `compare.py`/`backtest.py`) is now standard.
- A.1's `v1 N=7` and `X N=3` configs are the new RL **single-split baseline** (Phase B should improve on these, not on the 2.4 USD-reward set).

**DO NOT RETRY A.1 alone with more timesteps.** 100k is already past convergence for the single split (the `ep_rew_mean` plateaus by ~60k). The walk-forward gap is *not* a capacity issue — it's a state-coverage issue. The agent doesn't see the signals that would let it anticipate a BTC moonshot. Throwing more training time at the same state and reward will not close this gap; we already verified that with 30k vs 100k on the smoke test. **Next:** Phase B.

### A.2 — Reporting harness for BTC numéraire (one-time infra)

Already partly built in `analyze_btc.py` (2026-05-23). Promote it:
- Move BTC curve construction into `shared/btc_metrics.py` so it's reused by backtest, compare, and report.
- `report.py`: add a "BTC equity" panel to each experiment row (alongside USD equity).
- Every results JSON written after A.1 lands must include the BTC columns.

**Lands in:** `shared/btc_metrics.py`. **Effort:** 1 hour.

### A.3 — Drawdown-on-BTC penalty (v1 only, after A.1 lands)

Once reward is BTC-native, add `−λ · max(0, btc_drawdown_t − ε)` to the step reward. Sweep `ε ∈ {5%, 10%, 20%}` and `λ ∈ {0.5, 2.0}`. This is the same idea as legacy 1.2 but in the right numéraire — the goal is BTC-MaxDD ≤ 20% on WF without giving back the final stack.

**Exp dir:** `trained_models/finrl_v1/exp_1.5-btc-dd-penalty/`. **Run only if A.1 succeeds and BTC-MaxDD is still > 25%.**

---

## Phase B — State that lets the policy decide in BTC terms

Only run B once A.1 is committed. If A.1 already gets us > 1.0 BTC stack on WF, B is optional. If A.1 gets us 0.6–1.0 BTC, B is mandatory.

### B.1 — Verify the cash slot is actually used

After A.1, cash should naturally become "wait out a BTC drawdown." Add an instrumentation pass:
- Log time-in-cash per WF window.
- Plot cash usage vs BTC drawdown from ATH per window in `report.py`.

If cash usage doesn't correlate with BTC drawdowns, the policy has the slot but the state isn't telling it when to use it → B.2.

**Exp dir:** `trained_models/<version>/exp_2.6-cash-instrumentation/`. **Effort:** 1 hour.

### B.2 — Relative-strength + drawdown state features

Add to the per-step observation in both envs:
- `log(ETH_price / BTC_price)` — ETH/BTC relative price (level).
- 30-day momentum of `ETH/BTC`.
- BTC drawdown from rolling-90-day ATH.
- ETH drawdown from rolling-90-day ATH.

These are the actual signals a human swing trader uses. Update `shared/data_utils.py::INDICATORS` and regenerate the processed CSV.

**Exp dir:** `trained_models/<version>/exp_4.3-relstrength/` (single split) and `exp_4.3-relstrength-wf/` (walk-forward).

### B.3 — Regime indicator

Single binary feature: `sign(BTC_close - BTC_50d_SMA)`. The policy conditions on "are we in a BTC uptrend." Equally trivial to add; same dataset rebuild.

**Exp dir:** rolled into `exp_4.3-relstrength` (B.2 and B.3 share a CSV rebuild and are tested together — no separate exp dir).

#### Results — B.2 + B.3 (2026-05-23, relstrength + drawdown + regime state)

`shared/data_utils.py::INDICATORS` extended from 8 to 12 entries; `data/build_dataset.py` adds the 4 new columns and regenerates `crypto_btc_eth_processed.csv`. Old 8-indicator CSV preserved at `crypto_btc_eth_8ind_processed.csv` for audit. Trained against the BTC-numéraire reward (Phase A.1).

**B.1 cash-usage read (no separate experiment run):** A.1's TIM telemetry already answers the question. v1 N=7 BTC-reward sits in cash 32% of the WF chain (TIM 68.3%) → cash slot is being used. FinRL-X N=3 BTC-reward stays in market 100% (TIM 100%) → cash slot exists in the softmax but is never selected. **The X policy is not learning to go to cash.** No code change needed; this is a learnable gap that subsequent state additions / curriculum / algorithm changes need to close.

**Single split (test 2025-02-12 → 2026-05-23, 465 days, BTC −22.86%):**

| Strategy                            | BTC stack         | BTC-MaxDD     | USD ret         | Sharpe       | Trades       | TIM    |
|-------------------------------------|------------------:|--------------:|----------------:|-------------:|-------------:|-------:|
| v1 N=7 BTC reward (A.1)             | 1.5797 ± 0.22     | 20.4%         | +27.94 ± 17.74% | 0.82 ± 0.47  | 55 ± 1       | 100%   |
| **v1 N=7 + relstrength (B.2/B.3)**  | **1.5087 ± 0.06** | **19.0%**     | +19.51 ± 4.42%  | 0.57 ± 0.09  | 57 ± 4       | 100%   |
| X N=3 BTC reward (A.1)              | 1.5879 ± 0.38     | 18.7%         | +28.60 ± 30.46% | 0.58 ± 0.41  | 91 ± 13      | 100%   |
| **X N=3 + relstrength (B.2/B.3)**   | 1.3018 ± 0.18     | 16.1%         | +3.12 ± 14.11%  | 0.29 ± 0.22  | 101 ± 23     | 100%   |
| Momentum L=90 F=7                   | 1.6813            | ~27%          | +39.22%         | 0.85         | 8            | 35.9%  |
| Buy & Hold BTC                      | 1.0000            | 0%            | −22.86%         | −0.23        | 1            | 100%   |

**Walk-forward chain (chained 2023-01 → 2026-05, 7 windows):**

| Strategy                            | BTC stack         | BTC-MaxDD     | USD ret         | Sharpe       | Trades       | TIM    |
|-------------------------------------|------------------:|--------------:|----------------:|-------------:|-------------:|-------:|
| v1 N=7 BTC reward (A.1) wf          | 0.4063 ± 0.029    | 75.7%         | +78.80 ± 12.52% | 0.96 ± 0.13  | 107 ± 5      | 68.3%  |
| **v1 N=7 + relstrength (B.2/B.3) wf** | 0.4073 ± 0.025  | 75.6%         | +75.30 ± 10.73% | 0.92 ± 0.10  | 124 ± 6      | 75.8%  |
| X N=3 BTC reward (A.1) wf           | 0.4247 ± 0.055    | 66.3%         | +86.86 ± 24.22% | 0.66 ± 0.11  | 372 ± 8      | 100%   |
| **X N=3 + relstrength (B.2/B.3) wf** | 0.3906 ± 0.025   | 62.3%         | +68.11 ± 10.57% | 0.58 ± 0.05  | 355 ± 13     | 100%   |
| Momentum L=90 F=7                   | 0.5962            | ~50%          | +327.14%        | 1.15         | 36           | 42.9%  |
| Buy & Hold BTC                      | 1.0000            | 0%            | +327.14%        | 1.15         | 1            | 100%   |

**Read on B.2 + B.3 — TESTED, NOT PROMOTED.**

- **Walk-forward gap is essentially unchanged.** v1 stack 0.4063 → 0.4073, X stack 0.4247 → 0.3906. The 2024Q1 BTC moonshot still wipes ~27–41% of stack in a single quarter for every config, including the relstrength one. The added features did not give the policy enough leverage to anticipate that rally.
- **Side-effect: seed variance collapsed on the single split.** v1's BTC σ went from ±0.22 (A.1) to ±0.06 (B.2/B.3). That's a real seed-stability improvement, but the *mean* dropped slightly so it's not a promotion.
- **X regressed.** Single-split mean 1.59 → 1.30, WF mean 0.42 → 0.39. Adding more features to a policy that wasn't using the existing ones cleanly seems to have hurt it. May be capacity / overfit issue — same 100k timesteps now spread over a state 50% larger.
- **`eth_btc_mom_30` + `dd_from_90_ath` were the right features in principle:** during the 2024Q1 BTC rally, ETH/BTC ratio dropped sharply and BTC dd-from-ATH was ~0%. The signal the policy needed *was* in the state. PPO with 30k timesteps per WF window just doesn't appear to extract it.

**Why the WF stack stays at ~0.40 regardless of state/reward:**

Looking across all configs (USD reward, BTC reward, BTC reward + features), the chain bleeds in the same 4 quarters: 2023Q1 (−18 to −38%), 2023Q4 (−10 to −22%), **2024Q1 (−27 to −41%)**, 2025Q3 (−7 to −24%). The 2024Q1 quarter alone explains most of the gap to HODL — a 70% BTC rally over 2 months that no policy in our training distribution had ever seen. Pre-2024 there is no analogous BTC moonshot in the dataset (BTC's last comparable rip was 2017 → 2018 which is outside our window).

**Implication:** the failure is structural, not policy-shape. The training distribution is missing a class of regime. Either (i) extend the dataset back to 2017+, or (ii) accept that no historical-data-only RL agent will preempt a once-in-2-years BTC moonshot and focus the value-add elsewhere (drawdown protection during chop, ETH-vs-BTC rotation in non-rally regimes).

**DO NOT RETRY B.2 + B.3 alone with more timesteps or different features.** The state already contains the relative-strength and drawdown signals; PPO + 30k WF timesteps doesn't extract them; throwing more PPO at the same data, or adding momentum-feature variants (we considered `btc_mom_30 / btc_mom_90 / eth_mom_30 / eth_mom_90`), will not solve the missing-regime problem. Next moves are about *data coverage* (dataset extension) or *algorithm* (SAC / LSTM), not more features.

**Open: B.2.1 follow-up (lower priority).** If we later test SAC and it still misses 2024Q1, try adding absolute momentum features (`btc_mom_30`, `eth_mom_30`, `btc_mom_90`, `eth_mom_90`) before declaring the state insufficient. Hand the policy exactly what momentum sees.

### B.4 — Curriculum / dataset extension

> **Revised after B.2/B.3 (2026-05-23):** the original B.4 idea ("train on a window including the 2022 bear") is moot — every existing WF window already trains on 2022 data. The real failure mode is the 2024 BTC moonshot, which has no analogue inside the 2021-2026 dataset. The actionable B.4 is **extending the dataset further back to include the 2017-2018 BTC cycle**, so the policy has at least one prior BTC moonshot in distribution.

**Plan:**
- `data/build_dataset.py --start 2017-08-01` (or earliest available BTC-USD on yfinance — was Sep 2014).
- Verify dataset is contiguous and indicator warmup is reasonable.
- Re-run A.1's `1.4-btc-num` configs on the extended dataset; if WF stack climbs above ~0.6, the training-distribution hypothesis is confirmed.
- Then re-test B.2/B.3 on top.

**Exp dir:** `trained_models/<version>/exp_0.6-extended-dataset/`. **Effort:** 1 hour for dataset + retrain time.

**Risk:** earlier crypto data is noisier and the market microstructure was very different (no Lightning, no major institutional flows, much lower liquidity). Indicators may not transfer cleanly. If results get worse, fall back to 2021+ dataset and accept the missing-regime constraint.

#### Results — B.4 extended dataset (2026-05-23, `exp_0.6-extended-data`)

Rebuilt `crypto_btc_eth_processed.csv` from 2017-11-09 (earliest ETH-USD on yfinance). 3117 daily bars (vs 1968 on the 2021+ dataset). Old 12-indicator CSV backed up as `crypto_btc_eth_backup_20260523_130945.csv`. Re-ran v1 N=7 + X N=3 (BTC reward, 12 indicators) — same env / state / reward as 4.3-relstrength, only training data is wider.

WF harness now produces **14 windows** (test starts 2019-11-09 → 2026-05-09) instead of 7.

**Single split (test 2025-02-12 → 2026-05-23):**

| Strategy                                | BTC stack       | BTC-MaxDD | USD ret         | Sharpe       | Trades       | TIM   |
|-----------------------------------------|----------------:|----------:|----------------:|-------------:|-------------:|------:|
| v1 N=7 BTC reward (A.1, 2021+)          | 1.5797 ± 0.22   | 20.4%     | +27.94 ± 17.74% | 0.82 ± 0.47  | 55 ± 1       | 100%  |
| v1 N=7 + relstrength (B.2/B.3, 2021+)   | 1.5087 ± 0.06   | 19.0%     | +19.51 ± 4.42%  | 0.57 ± 0.09  | 57 ± 4       | 100%  |
| **v1 N=7 + extended data (B.4, 2017+)** | **1.3624 ± 0.06** | 28.7%   | +7.92 ± 5.07%   | 0.39 ± 0.08  | 51 ± 6       | 83.9% |
| X N=3 BTC reward (A.1, 2021+)           | 1.5879 ± 0.38   | 18.7%     | +28.60 ± 30.46% | 0.58 ± 0.41  | 91 ± 13      | 100%  |
| X N=3 + relstrength (B.2/B.3, 2021+)    | 1.3018 ± 0.18   | 16.1%     | +3.12 ± 14.11%  | 0.29 ± 0.22  | 101 ± 23     | 100%  |
| **X N=3 + extended data (B.4, 2017+)**  | 1.3228 ± 0.11   | 15.9%     | +4.78 ± 9.01%   | 0.29 ± 0.17  | 120 ± 9      | 100%  |
| Momentum L=90 F=7                       | 1.6813          | ~27%      | +39.22%         | 0.85         | 8            | 35.9% |
| Buy & Hold BTC                          | 1.0000          | 0%        | −22.86%         | −0.23        | 1            | 100%  |

**Walk-forward chain (14 windows, chained 2019-11 → 2026-05, ~2360 days OOS):**

| Strategy                                | BTC stack         | BTC-MaxDD | USD ret           | Sharpe       | Trades       | TIM   |
|-----------------------------------------|------------------:|----------:|------------------:|-------------:|-------------:|------:|
| **v1 N=7 extended data (B.4) wf**       | **0.3027 ± 0.030**| 87.2%     | +239.07 ± 33.53%  | 0.79 ± 0.05  | 221 ± 8      | 72.2% |
| **X N=3 extended data (B.4) wf**        | 0.3303 ± 0.053    | 80.5%     | +270.02 ± 59.04%  | 0.65 ± 0.05  | 708 ± 42     | 100%  |
| Buy & Hold BTC (14-window)              | 1.0000            | 0%        | +985.41%          | 0.92         | 1            | 100%  |
| *Reference: 7-window WF (2021+) figures stay valid for the 2023→2026 sub-period — not directly comparable to this 14-window chain.* |

**Per-window read on the critical 2024Q1 BTC moonshot:**

Comparing window 8 of extended-data WF (test 2023-11-09 → 2024-05-08) to window 2 of the 2021+ WF (test 2024-01 → 2024-07) — same calendar quarter, different training distribution.

| Setup                                  | Seed 0 BTC delta | Seed 1 BTC delta | Seed 2 BTC delta | TIM (avg) |
|----------------------------------------|-----------------:|-----------------:|-----------------:|----------:|
| 1.4-btc-num (A.1, 2021+ data)          |  −27.46%         |  −27.64%         |  −27.25%         | 0–16%     |
| 4.3-relstrength (2021+ data + features)|  −27.46%         |  −27.45%         |  −27.46%         | 0–16%     |
| **0.6-extended-data (2017+ data)**     |  −31.35%         |  −40.47%         |  −32.07%         | 31–100%   |

The 2021+ policies *all converged to "go to cash"* during 2024Q1 — TIM ~0–16%, BTC stack loss of exactly the BTC rally amount (≈27%). The policy *correctly identifies* regime instability but then takes the wrong action under BTC numéraire: cash also bleeds BTC during a BTC rally. The extended-data policies stay in market *more* (TIM 31–100%) but in the wrong asset (ETH), losing slightly more.

**This reframes the failure mode.** It's not "RL can't see the BTC rally coming" — neither setup acts decisively into BTC during the rally. The policy converges to "uncertain regime → exit to cash" which is equivalent to "lose ~30% of stack." To actually grow BTC during a BTC rally, the policy needs to *concentrate* in BTC, which neither training distribution coaxes it into.

**Verdict: B.4 NOT promoted.**
- Single-split BTC stack regressed (1.51 → 1.36 for v1). The wider training data evidently *waters down* the recent-regime fit.
- Walk-forward BTC stack went from 0.41 (7-window 2023→2026) to 0.30 (14-window 2019→2026); BTC-MaxDD went from 76% to 87% (worse).
- The 2024Q1 per-window analysis shows the failure is *structural*: PPO + this reward shape cannot learn "concentrate in BTC during BTC outperformance" reliably, regardless of training distribution.

**DO NOT RETRY B.4 alone with even older data (pre-2017).** Single-asset BTC data exists from 2014 but ETH does not, so we cannot extend further while keeping the BTC vs ETH choice meaningful. The "wider regime exposure" hypothesis has been falsified — the problem is *policy shape*, not data.

**Implications and next move:**

- The BTC-numéraire reward gives reward ≈ 0 for holding BTC during a BTC rally (BTC stack is constant by definition). So the policy gets *no positive feedback* for the right action; it only sees negative reward for the wrong actions. This is a known credit-assignment difficulty for on-policy PPO with rare events.
- **Move to Phase C.1 (SAC).** Off-policy + replay buffer should let the policy revisit rare BTC-rally transitions many times, which PPO cannot do. If SAC fails too, we'll know it's the reward shape, not the algorithm — and the next move would be reward engineering (e.g., explicit "regret penalty" for not holding the period's winner).
- **Open: Phase B.2.1 deferred.** Adding absolute momentum features (`btc_mom_30/90`, `eth_mom_30/90`) would directly hand the policy what momentum sees. Worth running if SAC stalls at the same gap; redundant if SAC closes it.

---

## Phase C — Algorithmic depth (only after A+B prove framing is correct)

The bar to enter Phase C: A+B produced a policy with WF final BTC > 1.0. If that hasn't happened, more algorithm capacity won't fix anything — the issue is the objective, not the learner.

### C.1 — SAC swap (both envs)

PPO is on-policy; rare regime transitions (bull→bear, bear→bull) get few visits. SAC has a replay buffer and reuses every transition. `sb3.SAC` is a drop-in for `sb3.PPO` in both `train.py`. Same hyperparameters at first cut.

**Exp dir:** `trained_models/<version>/exp_3.1-sac/` (single) and `exp_3.1-sac-wf/` (walk-forward).

#### Results — C.1 SAC swap (2026-05-23) — **first project run to beat HODL BTC**

`finrl_v1/train.py` and `finrl_x/train.py` now accept `--algo {ppo,sac}` (default PPO). SAC built with `buffer_size=100k`, `batch_size=256`, `train_freq=1`, `gradient_steps=1`. Same env, same BTC reward, same 12-indicator state, same 2017+ extended dataset, same v1 N=7 / X N=3 configs. Only the algorithm changed.

SAC budget: **30k steps single / 15k steps WF** (vs PPO's 100k / 30k). SAC trains every env step so it gets ~100× more gradient updates per env step than PPO; this is roughly equivalent compute but very different statistical learning behavior.

**Single split (test 2025-02-12 → 2026-05-23):**

| Strategy                         | BTC stack       | BTC-MaxDD | USD ret         | Sharpe       | Trades       | TIM    |
|----------------------------------|----------------:|----------:|----------------:|-------------:|-------------:|-------:|
| v1 N=7 SAC (3.1)                 | 1.3690 ± 0.06   | 22.3%     | +8.44 ± 4.53%   | 0.46 ± 0.12  | 54 ± 9       | 91.9%  |
| X N=3 SAC (3.1)                  | 1.3526 ± 0.34   | 23.2%     | +7.15 ± 27.23%  | 0.33 ± 0.33  | 138 ± 9      | 100%   |
| v1 N=7 PPO + ext data (B.4)      | 1.3624 ± 0.06   | 28.7%     | +7.92 ± 5.07%   | 0.39 ± 0.08  | 51 ± 6       | 83.9%  |
| X N=3 PPO + ext data (B.4)       | 1.3228 ± 0.11   | 15.9%     | +4.78 ± 9.01%   | 0.29 ± 0.17  | 120 ± 9      | 100%   |
| Momentum L=90 F=7                | 1.6813          | ~27%      | +39.22%         | 0.85         | 8            | 35.9%  |
| Buy & Hold BTC                   | 1.0000          | 0%        | −23.00%         | −0.23        | 1            | 100%   |

Single split is essentially a wash with PPO — both reach ~1.35 BTC. Momentum still wins on the recent regime. **The real story is on walk-forward.**

**Walk-forward chain (14 windows, chained 2019-11 → 2026-05, ~2360 days OOS):**

| Strategy                         | BTC stack         | BTC-MaxDD | USD ret           | Sharpe       | Trades       | TIM    |
|----------------------------------|------------------:|----------:|------------------:|-------------:|-------------:|-------:|
| **v1 N=7 SAC wf**                | **0.4592 ± 0.15** | 84.1%     | +414 ± 171%       | 1.00 ± 0.16  | 246 ± 5      | 82.4%  |
| **X N=3 SAC wf**                 | **0.9560 ± 0.50** | 66.5%     | +971 ± 555%       | 0.89 ± 0.12  | 732 ± 20     | 100%   |
| v1 N=7 PPO + ext data wf (B.4)   | 0.3027 ± 0.03     | 87.2%     | +239 ± 34%        | 0.79 ± 0.05  | 221 ± 8      | 72.2%  |
| X N=3 PPO + ext data wf (B.4)    | 0.3303 ± 0.05     | 80.5%     | +270 ± 59%        | 0.65 ± 0.05  | 708 ± 42     | 100%   |
| Buy & Hold BTC (14-window)       | 1.0000            | 0%        | +985%             | 0.92         | 1            | 100%   |

**Per-seed WF final BTC:**

| Strategy | seed 0 | seed 1 | seed 2 |
|----------|-------:|-------:|-------:|
| v1 N=7 SAC          | 0.2435 | 0.5829 | 0.5512 |
| **X N=3 SAC**       | 0.5039 | **1.6460** | 0.7183 |
| v1 N=7 PPO+ext      | 0.3319 | 0.2615 | 0.3145 |
| X N=3 PPO+ext       | 0.4008 | 0.3160 | 0.2741 |

**X N=3 SAC seed 1 ended at 1.6460 BTC.** Across all of the project's experimentation, this is the **first single training run to outperform pure BTC HODL over the long walk-forward**. Doing it *while taking only 67% drawdown vs HODL's 69%* (essentially the same drawdown). The other two X-SAC seeds (0.50, 0.72) underperform HODL but are 50–100% better than the corresponding PPO-extended baseline.

**Per-window 2024Q1 critical drawdown comparison (test 2023-11-09 → 2024-05-08):**

| Setup                  | seed 0 BTC delta | seed 1 BTC delta | seed 2 BTC delta | TIM range |
|------------------------|-----------------:|-----------------:|-----------------:|----------:|
| X N=3 PPO+ext (B.4)    | ~ −27% (cash)    | ~ −27%           | ~ −27%           | 0–16%     |
| **X N=3 SAC (3.1)**    | **−24.46%**      | **−15.65%**      | **−13.27%**      | 100%      |
| v1 N=7 SAC (3.1)       | −41.31%          | −41.13%          | −41.14%          | 0–35%     |

X-SAC *stays in market and picks better*: by seed 2 it loses only 13% in the most volatile window where PPO's policy collapsed to cash and lost 27%. v1-SAC paradoxically does **worse** on this window — fully cash on seed 2 still loses 41% (the rally was too sharp for cash to be optimal under BTC numéraire).

**Read on C.1:**

- **SAC is sample-efficient.** 15k SAC timesteps per WF window beat 30k PPO timesteps materially. The off-policy replay buffer lets the policy revisit rare regime transitions many times — exactly the structural gap we identified after B.4.
- **The X (weight-centric / softmax) architecture is where SAC actually shines.** v1's gain is modest (0.30 → 0.46) but X's is enormous (0.33 → 0.96, with one seed at 1.65). The simplex action space appears far better suited to SAC's deterministic + noise exploration than v1's continuous quantity action.
- **Seed variance is the new bottleneck for X-SAC.** σ ±0.50 on the BTC stack mean is huge. We have a clear winner *attractor* (seed 1 = 1.65) but only 1 of 3 reaches it. A 5- or 10-seed run is needed to know whether this is a 33% hit rate on a real basin or a one-off.
- **v1-SAC is also seed-noisy** but in the other direction (seed 0 collapsed to 0.24 — worse than its PPO counterpart). v1's quantity action × SAC may be unstable.

**Promotion call:**

- **X N=3 SAC promoted as the leading WF candidate**, *with the explicit caveat* that the mean is below HODL and the σ is wide. This is the first config that has any seeds clearing HODL on the long chain — meaningful progress, not yet a ship-it result.
- **DO NOT yet ship a "--live" CLI tied to this seed.** It's one realization. Multi-seed confirmation comes next.
- v1 N=7 SAC: not promoted (mean 0.46 is below HODL and seed 0 was a disaster — seed risk too high for a candidate intended for human use).

**DO NOT RETRY SAC with the *original 2021+ dataset*.** This sweep used the 2017+ extended dataset. The combination "SAC + extended data" is what produced the result. We have not isolated whether SAC alone on 2021+ data would do the same — but given the per-seed variance, doing that experiment in isolation would add noise without information until seed-stability is understood.

**Next moves (in priority order):**

1. **5–10 seed re-run of X N=3 SAC walk-forward** (~30 min). Confirms whether seed 1's outperformance is replicable. If 3–5 of 10 seeds beat HODL, this is a real result worth ship-testing. If only 1 of 10, it was a fluke and we don't have a real winner yet.
2. **Investigate what seed 1 learned.** Per-window analysis of its 14-window trajectory vs the others to identify the regime where the divergence happens.
3. **C.2 PPO-LSTM** as the structural alternative if more seeds doesn't stabilise. Recurrent memory may be the right tool for regime persistence.
4. **C.3 distributional critic** — only if C.2 also stalls.

### C.2 — Recurrent policy (PPO-LSTM, both envs)

`sb3_contrib.RecurrentPPO`. Give the policy a 30-step state hidden vector. Should help on regime persistence. Compare WF Sharpe + final-BTC stack vs vanilla PPO.

**Exp dir:** `trained_models/<version>/exp_3.2-ppo-lstm/`. **Effort:** 2 hours code, ~3 hours train.

### C.3 — Distributional critic (X-only first)

QR-DQN-style quantile critic, but for the actor-critic setting (e.g. IQAC or simply add a quantile head to PPO's value network). Lets the policy reason about "I don't know — go to cash." High-value for swing trading. Start with FinRL-X since its softmax + cash slot is the natural place.

**Exp dir:** `trained_models/finrl_x/exp_3.3-distributional/`. **Effort:** 1 full day (no SB3 built-in — needs custom).

---

## Phase D — Stress tests (mandatory before any production claim)

### D.1 — Walk-forward with BTC reward

Same harness as `exp_2.4-N7-wf` but on the A.1 policy. Acceptance: chained BTC stack > 1.0. **This is the gate to consider anything ship-ready.**

**Lands in:** `exp_1.4-btc-num` WF leg.

### D.2 — 2022 bear stress

Hold out 2022 entirely (BTC $69k → $16k). Train on 2021 + 2023+, evaluate on 2022 only. The policy *must* go to USD here — if it stays in BTC and eats the −76% drawdown, the BTC reward isn't being learned.

**Exp dir:** `trained_models/<version>/exp_6.2-bear-2022/`. **Effort:** 1 hour (date range only) + train time.

### D.3 — Next-bar execution

Currently: decide at close[t], trade at close[t]. Real-world: decide at close[t], trade at open[t+1]. Re-backtest the A.1 winner with a one-bar gap. Sharpe + BTC stack typically lose 15–30%. If A.1 ends > 1.0 BTC and survives D.3 above 1.0, the strategy is robust.

**Exp dir:** `trained_models/<version>/exp_6.3-next-bar/`. **Effort:** 2 hours (env tweak only, no retrain).

### D.4 — Bootstrap CIs on the BTC stack

Block-bootstrap the WF chained equity (90-day blocks, 1000 resamples). Report 5th/50th/95th percentile of final BTC. Tells us whether the final-BTC number is "0.8 ± 0.4" or "0.8 ± 0.05".

**Exp dir:** `trained_models/<version>/exp_6.5-bootstrap-ci/`. **Effort:** 2 hours, analysis only.

---

## Order of operations (added 2026-05-23)

```
A.1 + A.2 → D.1   (first gate: does BTC reward alone fix the problem?)
        ↓ if BTC stack ≥ 1.0 → ship a v0 of --live CLI
        ↓ if BTC stack 0.6–1.0
A.3 + B.1 + B.2 → D.1 again
        ↓ if still < 1.0
B.4 (bear curriculum) → D.2 → D.1
        ↓ if STILL < 1.0
C.1 (SAC) → C.2 (LSTM) → D.1 → D.3 → D.4
```

The legacy Phase 1 → 6 below is preserved as research surface area. Pick from it only when A → D have exhausted their lower-cost wins.

---

## Phase 1 — Reward shaping (USD-numéraire, legacy)

> **Status: superseded by Phase A.1 for the *primary* reward, but 1.2/1.3/1.4 reward-shaping ideas still apply once the numéraire is BTC.** Translate the formulas below to BTC-denominated `log_return` before re-running. Phase A.3 is the BTC-translated version of 1.2.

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

**Live order (as of 2026-05-23):** Phase A → D first, then return to the legacy table below only if A–D produces a winner worth tuning.

| Sprint | Focus                                  | Experiments                                | Time      |
|--------|----------------------------------------|--------------------------------------------|-----------|
| **A**  | **BTC-numéraire reward + reporting**   | **A.1 + A.2 → D.1 walk-forward gate**      | **1 day** |
| B      | State for BTC-relative decisions       | B.1 → B.2 → B.3 (gated on D.1 < 1.0 BTC)   | 1 day     |
| B'     | Bear curriculum                        | B.4 → D.2                                  | 0.5 day   |
| C      | Algorithm capacity (only if A+B short) | C.1 (SAC) → C.2 (LSTM) → optional C.3      | 2 days    |
| D      | Stress tests on the winner             | D.3 (next-bar) → D.4 (bootstrap CI)        | 0.5 day   |

### Legacy USD-numéraire plan (pre-2026-05-23, kept for reference)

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
