# Promoted signals — reproducible production recipes

This file documents the **winning policies** of the project. Every entry here is
ship-ready: the CLI to reproduce it lives below, the trained model weights are
checked into `trained_models/`, and the metrics are validated on the most
recent walk-forward chain.

> **Hierarchy of trust:** in case of conflict, this file wins over ROADMAP.md
> (which is a journal of every experiment, not all of them winners). If you're
> deploying a signal, copy from here, not from the journal.

## E.17 (canonical) — E.14 + drawdown-penalty reward (λ=0.15), honest crowd vote

**The project's best policy, and the first validated *honestly* (no test-set
peeking). Same architecture as E.14 but with a drawdown-penalty reward; beats
HODL out-of-sample on stack AND drawdown AND seed reliability — on the
2024–2026 chain. NOTE (caveat 1 below): it is regime-specific, not multi-year
robust — over a 2023–2026 chain it falls below HODL. Ship as a 2024–2026-style
signal with ongoing re-validation, not as an all-weather engine.**

### Headline metrics — honest walk-forward crowd vote (no seed/k selection)

Evaluated with `select_ensemble_oos.py`: every seed votes every window, seed
selection only ever uses *prior* windows. This is the lookback-free number; it is
**stable at both 10 and 20 seeds (1.545 either way)**.

| Metric | E.17 (λ=0.15) | E.14 baseline (honest) |
|------------------------|-----------------|-----------------|
| BTC stack final        | **1.545**       | 1.209           |
| BTC-CAGR               | **+23.1%**      | +9.5%           |
| Trades / year          | **1.9**         | 1.0             |
| BTC max drawdown       | **36.6%**       | 50.7%           |
| Calmar (CAGR/MaxDD)    | **0.63**        | 0.19            |
| per-seed beat-HODL     | **85% (17/20)** | 82%             |

Promotion rule satisfied honestly: ✓ stack (+28%), ✓ drawdown (−14 pts), ✓
reliability; trades 1.9/yr is trivially inside the ~20/yr goal budget.

### What changed vs E.14 (one variable)

Reward becomes `log(BTC_eq_t / BTC_eq_{t-1}) − λ·current_BTC_drawdown`, λ=0.15.
The drawdown term penalises holding through BTC-denominated drawdown, steering the
policy toward decisive cash/asset flips that dodge the worst legs. λ swept
{0.15, 0.20, 0.30, 0.50}: 0.15 is the knee (higher λ scrambles the policy or
over-suppresses risk). Everything else is identical to E.14 below.

### Reproduction

Identical to the E.14 recipe below, with two changes:
1. add `--reward-mode btc_log_dd --dd-penalty-lambda 0.15` to every `train` call;
2. use exp dir `3.17b-ddpen015-3asset-wf`, train **20 seeds** (0–19);
3. **evaluate with the honest crowd vote**, not test-set ensemble selection:

```bash
python -m select_ensemble_oos --exp 3.17b-ddpen015-3asset-wf \
    --seed-pool 0-19 --top-k 20 --recurrent \
    --data-path data/crypto_btc_eth_sol_processed.csv \
    --decision-freq 30 --train-years 4
# → BTC 1.545 / CAGR +23.1% / DD 36.6% / Calmar 0.63 / 1.9 trd-yr
```

`--top-k 20` on a 20-seed pool = plain majority vote of all seeds (no selection).

### Caveats carried forward

1. **Regime-specific — NOT validated multi-year (important).** The 1.545 / +23%
   headline is measured on the **2.1-year chain (2024–2026)**. When the OOS chain
   is extended back to 2023 (E.21, 3yr-train, 3.1yr chain), the *same* policy
   falls **below HODL (0.857 BTC, −4.9%, 59.7% DD)** and is barely better than the
   E.14 baseline on that chain. A single earlier-regime window (~−35% BTC-relative)
   catches every seed. **Treat E.17 as a strong 2024–2026 signal, not a proven
   all-weather engine.** Re-validate as forward data accrues.
2. **200% needs leverage, and leverage isn't low-risk here.** The honest edge is
   ~+23% CAGR @ 36.6% DD (on the favorable chain); 3× leverage → ~110% drawdown.
   The 36.6% DD is a structural floor (E.19 proved it can't drop without killing
   return). 200%+low-risk is not attainable on BTC/ETH/SOL with these methods.
3. **Architecture caps at 3 assets.** Adding crypto assets under Discrete(N+1)
   hurts (E.15 BNB, E.22 XRP/DOGE both fell below HODL) — the action-space
   widening dominates any diversification benefit.

---

## E.14 (predecessor — superseded by E.17) — RecurrentPPO + BTC/ETH/SOL + monthly discrete + ensemble

**Was the project's best policy; superseded by E.17 (same architecture + a
drawdown-penalty reward). NOTE the headline below (1.821 / +33%) was *test-set
selection bias* — honestly selected (only on past windows) E.14 is ≈ break-even
with HODL (0.996 BTC) and its honest crowd vote is 1.209 / +9.5% / 50.7% DD.
Kept for the architecture spec and reproduction recipe, which E.17 reuses.**

### Headline metrics (5-yr OOS chain 2024-04 → 2026-05, ensemble of seeds 16, 7, 0)

| Metric                 | Value           |
|------------------------|-----------------|
| BTC stack final        | **1.821**       |
| BTC-CAGR               | **+33.16%**     |
| Trades / year          | **3.3**         |
| Time in market         | varies per window |
| BTC max drawdown       | **35.5%**       |
| Beats HODL?            | ✓ (by 82%)      |

With **5× leverage** applied to the unleveraged signal (theoretical upper bound, see ROADMAP § E.14):
BTC stack 20.03 / CAGR **+317.91%** / Max DD 88.9% (no margin liquidation). Real funding-cost-adjusted result is ~+270-300% CAGR.

### Architecture

- **Policy:** RecurrentPPO (sb3-contrib), `MlpLstmPolicy`, `lstm_hidden_size=16`, `n_lstm_layers=1`, no MLP head.
- **Action space:** `Discrete(4)` — `{0: all-BTC, 1: all-ETH, 2: all-SOL, 3: all-cash}`.
- **State space:** 1 cash weight + 3 asset weights + 12 indicators × 3 assets = 40-dim.
- **Reward:** `log(BTC_eq_new / BTC_eq_old)` per macro-step (BTC-numéraire log-return).
- **Decision frequency:** every 30 calendar days.
- **Asset universe:** BTC, ETH, SOL (Yahoo Finance daily OHLCV, 2020-04-10 → present).
- **Training:** 4-year rolling window per WF fold, 6-month test window, 6-month step.
- **Hyperparameters:** SB3 PPO defaults except `policy_kwargs={"lstm_hidden_size": 16, "n_lstm_layers": 1, "net_arch": []}`. `total_timesteps=15000` per fold.

### Reproduction — full pipeline from clean checkout

#### 1. Rebuild the 3-asset dataset (only needed if changes to `data/` since last build)

```bash
source .venv/bin/activate
python -m data.build_dataset \
    --start 2020-04-01 \
    --out data/crypto_btc_eth_sol_processed.csv \
    --no-backup
```

This requires SOL to be in `TICKERS` in `data/build_dataset.py` (currently the case).

#### 2. Train 10 seeds (one walk-forward sweep per seed)

```bash
for SEED in 0 1 2 3 4 5 6 7 8 9; do
    python -m finrl_x.train \
        --algo ppo --recurrent --discrete \
        --lstm-hidden 16 \
        --train-years 4 --decision-freq 30 \
        --data-path data/crypto_btc_eth_sol_processed.csv \
        --walkforward --total-timesteps 15000 \
        --exp 3.14-recurrent-3asset-wf --seed $SEED
done
```

Train time: ~6 min per seed × 10 seeds = ~1 hour.

#### 3. Per-seed backtest (writes results.json per window + walkforward_seed_N.json aggregate)

```bash
for SEED in 0 1 2 3 4 5 6 7 8 9; do
    python -m finrl_x.backtest \
        --algo ppo --recurrent --discrete \
        --train-years 4 --decision-freq 30 \
        --data-path data/crypto_btc_eth_sol_processed.csv \
        --walkforward --exp 3.14-recurrent-3asset-wf --seed $SEED
done
```

#### 4. Rank seeds and pick the best ensemble

`select_ensemble.py` reads all `walkforward_seed_*.json` files in the exp dir,
ranks them by BTC final, warns about seeds that converged to the same policy
(tied BTC final → only one buys you ensemble diversity), and optionally
backtests every 3-combination from the top-K to find the empirical winner.

```bash
# Rank (cheap — reads saved JSONs only)
python -m select_ensemble --exp 3.14-recurrent-3asset-wf --top-k 5

# Auto-test every 3-combo from top-5 (runs ensemble C(5,3)=10 times)
python -m select_ensemble --exp 3.14-recurrent-3asset-wf \
    --top-k 5 --test-ensembles \
    --data-path data/crypto_btc_eth_sol_processed.csv \
    --recurrent --decision-freq 30 --train-years 4
```

The rank output marks top-K with ★ and includes the default ensemble command.

#### 5. Run the chosen ensemble

The overnight-discovered winner uses seeds 16, 7, 0:

```bash
python -m ensemble_backtest \
    --exp 3.14-recurrent-3asset-wf \
    --seeds 16,7,0 \
    --train-years 4 \
    --decision-freq 30 \
    --data-path data/crypto_btc_eth_sol_processed.csv \
    --recurrent \
    --out-exp 3.14-ensemble-16-7-0
```

This will print:

```
Ensemble BTC final: 1.821  CAGR +33.16%
Trades total:       7  (3.3/yr)
TIM:                19.9%
BTC max drawdown:   35.55%
```

### Choosing seeds for the ensemble (rules of thumb)

The 3-seed majority-vote ensemble is sensitive to which seeds are included.
Empirically (E.14):
- The best seed alone (seed 7 or 16) gives ~1.80 BTC (+32% CAGR).
- The best 3-seed ensemble (16, 7, 0) gives **1.821 BTC (+33% CAGR)** —
  marginally better than the best individual, and substantially lower
  drawdown by spreading regime risk.
- **Ensemble quality is NOT strictly monotonic in seed rank.** The overnight
  winner ensemble includes seed 0 (individual rank 13 in the 20-seed pool)
  because it brings a *different* per-regime decision pattern that
  complements seeds 16 and 7. Higher-ranked seeds 3/4/9 produced identical
  policies (tied at 1.554 BTC) — adding them buys no diversity.
- Adding more seeds (4, 5+) dilutes the ensemble back down to ~1.4 BTC
  (lower-rank seeds drag majority votes toward worse decisions).
- Probability averaging (`--method probs`) regresses the ensemble; majority
  vote (default) is preferred.

**On a fresh retraining**, the specific seed *integers* in the winning
ensemble will differ from 16, 7, 0 (PyTorch random init isn't deterministic
across machines / library versions). Use `select_ensemble.py --top-k 10
--test-ensembles` to find the new best.

### Files of record

- Training weights: `trained_models/finrl_x/exp_3.14-recurrent-3asset-wf/window_*/seed_*/recurrent_ppo.zip`
- Per-window backtest: `trained_models/finrl_x/exp_3.14-recurrent-3asset-wf/window_*/seed_*/results.json`
- Per-seed aggregate: `trained_models/finrl_x/exp_3.14-recurrent-3asset-wf/walkforward_seed_*.json`
- Ensemble result: `trained_models/finrl_x/exp_3.14-ensemble-16-7-0/walkforward_seeds_16_7_0.json`
- Dataset: `data/crypto_btc_eth_sol_processed.csv`

### Known caveats

1. **OOS chain is only 2.1 years** (2024-04 → 2026-05). With 4-yr training and SOL data starting 2020-04, only 5 walk-forward folds fit. Need more years of forward data for robust validation.
2. **3-asset oracle ceiling is +236% CAGR** on this 5-window chain (`oracle_ceiling.py`; 4-asset/+BNB lifts it to +291% but is *less* capturable — see ROADMAP E.15). Our policy at +33% captures ~14% of the oracle — headroom exists but so do hard signal limits.
3. **The +33% headline is tail luck (2/40 seeds = 5%).** Validation hardening (ROADMAP "E.14 validation hardening") trained a 40-seed pool: 82% beat HODL, but only **2/40 reach the +30% basin** and the record seed (16) is one draw. The **dependable expectation is the +20% basin (1.45-1.55 BTC, ~28% of seeds)**, mean ~+10-20% CAGR. Quote +20%, not +33%, as the reliable number. Always train 10+ (ideally 20+) seeds; never rely on a single seed.
4. **Regime-fragile over longer windows.** Retrained with 3yr windows over a 3.1yr OOS chain (2023-04 → 2026-05), only **2/10 seeds beat HODL (mean 0.879 — below HODL)**. The +33% result depends on the favorable 2024-2026 window; it is NOT validated as a multi-year-robust engine. The seemingly-great 3yr ensemble (2.518 BTC) is lookback-selected on the test set and carries 52% MaxDD — do not trust it.
5. **Leverage is an execution-time choice**, not built into the trained policy. The +200% target is reached only via 3-5× leverage on this signal; real leveraged execution must account for funding rates (3-15%/yr at 5× on crypto perpetuals) and slippage on liquidation events.
6. **Methodology debt:** seed selection currently peeks at the test set. A trustworthy pipeline must pick the ensemble seeds on a held-out validation split, not on OOS btc_final.

---

## E.13 (legacy fallback) — RecurrentPPO + BTC/ETH only

If 3-asset data (SOL) is unavailable, this is the 2-asset fallback.

| Metric                 | Value           |
|------------------------|-----------------|
| BTC stack final (ens 8, 6, 1) | 1.589   |
| BTC-CAGR               | +10.89%         |
| Trades / year          | 3.1             |
| BTC max drawdown       | ~70%            |

Reproduction (only differences from E.14): drop `--data-path` (use default 2-asset CSV), exp dir is `3.13-recurrent-wf`, ensemble seeds are 8, 6, 1.

```bash
# Train (10 seeds, default 2-asset)
for SEED in 0 1 2 3 4 5 6 7 8 9; do
    python -m finrl_x.train \
        --algo ppo --recurrent --discrete \
        --lstm-hidden 16 \
        --train-years 4 --decision-freq 30 \
        --walkforward --total-timesteps 15000 \
        --exp 3.13-recurrent-wf --seed $SEED
done

# Ensemble
python -m ensemble_backtest \
    --exp 3.13-recurrent-wf \
    --seeds 8,6,1 \
    --train-years 4 --decision-freq 30 \
    --recurrent \
    --out-exp 3.13-ensemble-8-6-1
```
