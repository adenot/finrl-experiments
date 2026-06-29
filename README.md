# finrl-experiments — growing a Bitcoin stack with reinforcement learning

A research project that trains reinforcement-learning agents to **swing-trade BTC / ETH / SOL with the goal of ending up holding _more Bitcoin_ than you started with.**

The twist that shapes everything here: **Bitcoin is the scoreboard, not US dollars.** A strategy that makes a great-looking USD return but ends with fewer BTC than simply holding Bitcoin is, by this project's definition, *worse than doing nothing*. Every result below is measured in **BTC stack** — your equity re-priced in Bitcoin, normalised to `1.0` at the start. Above `1.0` means you out-stacked HODL; below `1.0` means HODL beat you.

> ⚠️ **This is a research repository, not financial advice and not a trading bot you should point at real money.** It documents an honest, often *negative*, exploration of how hard it is to beat buy-and-hold Bitcoin. Read the caveats — especially [the statistical-power finding](#the-most-important-finding-honesty-about-what-we-can-prove). Past backtested performance says nothing about the future. Do your own research.

---

## The big idea

Most crypto "trading bot" projects optimise for USD profit. This one starts from a harder, more honest question:

> Over the last few years, could an RL agent have **grown a pile of Bitcoin** by occasionally rotating into ETH, SOL, or cash — and back — better than someone who just bought BTC and held?

That reframing changes the whole design:

- **USD is just another asset** to rotate into and out of. Sitting in cash is a position, not a baseline.
- **The benchmark is HODL-BTC**, whose BTC stack is exactly `1.0` forever by definition. Beating it is genuinely hard.
- **We want a _signal_, not an autopilot.** A human reads the agent's monthly call and acts. So we reward **few, decisive trades** (~1–4 per year) over constant fine-grained rebalancing — even if the equity curves look similar.

---

## Two implementations, benchmarked head-to-head

The repo hosts **parallel RL allocators** trained on identical data, splits and fees, so differences reflect *modelling choices*, not data plumbing:

| | `finrl_v1` (`CryptoEnv`) | `finrl_x` (`WeightCryptoEnv`) |
|---|---|---|
| **Action** | quantity to buy/sell per asset | scores → softmax → target portfolio weights |
| **Lineage** | FinRL classic (`env_multiple_crypto.py`) | FinRL-X weight-centric architecture |
| **Cash** | implicit residual | explicit slot in the softmax |

The winning policies (below) are built on `finrl_x` with a **RecurrentPPO (LSTM)** brain and a **discrete monthly decision**: each month the agent picks one of `{all-BTC, all-ETH, all-SOL, all-cash}`.

---

## Methodology in plain English

A few principles keep the results honest — they matter more than any single number:

1. **BTC-numéraire everywhere.** Headline metric is `final_BTC_stack`. We always report it next to USD Sharpe / drawdown, never instead of it.
2. **Walk-forward, not one lucky split.** Train on a rolling 4-year window, test on the *next* 6 months, slide forward, repeat. Stitch the test segments into one out-of-sample (OOS) curve. The agent is never scored on data it trained on.
3. **Many seeds, not one.** The same recipe lands in different places depending on random initialisation, so we train 10–20 seeds and look at the *distribution*, not the best draw. A great single seed is usually luck.
4. **Honest ensembling.** When seeds "vote" on the monthly call, seed selection only ever uses *past* windows — never a peek at the test set. (Peeking is exactly what inflated an early headline from `1.21` to a too-good `1.82`.)
5. **A strict promotion rule.** A change only "wins" if it improves ≥2 of {BTC stack, BTC max-drawdown, trades/year} without hurting the third beyond its noise band. **Pure return wins are treated as suspect.**
6. **Report the noise band.** Every result carries a bootstrap confidence interval, because (spoiler) the dataset is short and the error bars are wide.

New here? The [`GLOSSARY.md`](GLOSSARY.md) defines every acronym (CAGR, MaxDD, Calmar, TIM, WF, OOS, …).

---

## The headline result — the promoted signal

The project's best, honestly-validated policy is **E.17**. Full reproduction recipe lives in [`PROMOTED_SIGNALS.md`](PROMOTED_SIGNALS.md).

**E.17 = RecurrentPPO + BTC/ETH/SOL, monthly all-in/all-cash decisions, with a drawdown-penalty reward** that nudges the agent toward decisive flips that dodge the worst legs. Evaluated with the honest crowd vote (no test-set peeking) on the **2024–2026** chain:

| Metric | **E.17 (promoted)** | E.14 (predecessor) | HODL-BTC |
|---|---|---|---|
| **BTC stack (final)** | **1.545** | 1.209 | 1.000 |
| **BTC-CAGR** | **+23.1%** | +9.5% | 0% |
| **BTC max drawdown** | **36.6%** | 50.7% | — |
| **Calmar (CAGR/MaxDD)** | **0.63** | 0.19 | — |
| **Trades / year** | **1.9** | 1.0 | 0 |
| **Seeds that beat HODL** | **85%** | 82% | — |

So on that window: **~1.5× the Bitcoin, lower drawdown, and fewer than two trades a year** — squarely a human-executable swing signal.

Two older recipes are kept for reference: **E.14** (the predecessor E.17 was built from) and **E.13** (a 2-asset BTC/ETH fallback for when SOL data isn't available).

---

## The honest catch ⚠️

E.17's headline is measured on a **favourable 2.1-year window (2024–2026)**. Extend the test back to include **2023** and the *same policy falls below HODL* (≈`0.86` BTC) — a single earlier regime catches every seed. So E.17 is a **strong signal for 2024–2026-style conditions, not a proven all-weather engine.** It should be re-validated as new data arrives, not deployed blind.

There are two more structural walls the project hit and documented honestly:

- **More assets hurt.** Adding BNB (E.15) or XRP/DOGE (E.22) widened the action space faster than diversification helped — both fell below HODL. The architecture tops out at 3 assets.
- **Low-drawdown + huge returns isn't on the menu.** The ~36% drawdown is a structural floor; the headline "200% returns" target is only reachable with 3–5× leverage, which re-introduces the very risk we were trying to avoid (funding costs, liquidation).

---

## The most important finding: honesty about what we can prove

The single most valuable result in this repo isn't a trading edge — it's a **measurement of how little the data can tell us.**

A bootstrap noise band (10k resamples) on the honest crowd-vote curve revealed the project has **near-zero statistical power**:

| Chain | Point estimate | 90% CI on final BTC | P(end up losing BTC) |
|---|---|---|---|
| E.17, 2024–26 (favourable) | 1.545 | **[0.67, 3.52]** | **19%** |
| E.17, 2023–26 (regime test) | 0.857 | **[0.33, 2.27]** | **60%** |

**E.17's "win" over its predecessor is not statistically real** — the estimates sit deep inside each other's confidence intervals. With only 5–7 walk-forward windows, a few-percent annual edge is dwarfed by the volatility of the BTC-relative path. **Reliability across regimes is, with this much data, essentially unmeasurable.**

This is why the repo refuses to over-claim. The takeaway most crypto-ML projects skip: *with a few years of daily data, you usually cannot prove you've beaten Bitcoin — and pretending otherwise is how people fool themselves.*

---

## A condensed tour of the experiments

The full journal is in [`ROADMAP.md`](ROADMAP.md) (~75 experiments). The arc:

| Stage | What we tried | What we learned |
|---|---|---|
| **Phase 0** | Instrumentation: trade counting, multi-seed, walk-forward, dashboard | built the honest measuring stick first |
| **Phase A–D** | Re-anchor reward to BTC, not USD | agents that "won" in USD were *losing the BTC race* every time BTC ripped |
| **Phase E (cadence)** | Decide monthly instead of every few days | matched the ~7–20 trades/yr human-signal goal; collapsed overtrading |
| **E.10–E.13** | Add SOL (3 assets); switch to RecurrentPPO + LSTM | memory of recent regime + a third asset both helped |
| **E.14** | 3-asset recurrent + seed ensemble | strong — *but* its flashy headline was test-set selection bias |
| **E.17** ⭐ | E.14 + a drawdown-penalty reward | **the promoted signal**: 1.545 BTC, lower drawdown, ~2 trades/yr |
| **E.15 / E.22** | 4th, 5th, 6th assets (BNB, XRP, DOGE) | dead end — wider action space beat the diversification gain |
| **EVAL.1** | Bootstrap confidence intervals | **near-zero statistical power**; stop over-reading 0.1-BTC gaps |
| **E.28** | Block-bootstrap regime augmentation | first to beat HODL on the hard 2023–26 chain — but on essentially one window |
| **E.31** | Blend a BTC-defensive + an alt-aggressive policy | first to clear HODL on *both* chains; leading research direction, not yet promoted |

---

## Repository layout

```
finrl/
├── data/                    # BTC/ETH/SOL daily OHLCV + technical indicators
├── shared/                  # data loading, splits, BTC metrics, walk-forward
├── finrl_v1/                # implementation 1 — units-based action (env, train, backtest)
├── finrl_x/                 # implementation 2 — weight-based action (env, train, backtest)
├── baselines/               # momentum / consensus comparison strategies
├── trained_models/          # model weights + per-experiment results
├── analyze_btc.py           # re-prices every strategy in BTC terms
├── compare.py               # side-by-side metrics across implementations
├── ROADMAP.md               # the full experiment journal (source of truth)
├── PROMOTED_SIGNALS.md      # the winning, reproducible recipes
└── GLOSSARY.md              # every acronym, defined
```

## Quick start

```bash
./setup.sh                       # one-shot: venv + pinned dependencies
source .venv/bin/activate

# Train + backtest the two baselines
python -m finrl_v1.train  && python -m finrl_v1.backtest
python -m finrl_x.train   && python -m finrl_x.backtest

# Side-by-side metrics, then the BTC-denominated view
python -m compare
python -m analyze_btc
```

To reproduce the promoted **E.17** signal end-to-end (train 20 seeds, evaluate with the honest crowd vote), follow the step-by-step recipe in [`PROMOTED_SIGNALS.md`](PROMOTED_SIGNALS.md).

---

## Reading guide

- **Want the recommended recipe?** → [`PROMOTED_SIGNALS.md`](PROMOTED_SIGNALS.md) (it wins over the journal in any conflict).
- **Want the full story, dead-ends included?** → [`ROADMAP.md`](ROADMAP.md).
- **Confused by an acronym?** → [`GLOSSARY.md`](GLOSSARY.md).

Built on [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) / `sb3-contrib`, with environments adapted from [FinRL](https://github.com/AI4Finance-Foundation/FinRL) and FinRL-X. Data is daily OHLCV from Yahoo Finance.

---

*Not financial advice. For research and educational use only.*
