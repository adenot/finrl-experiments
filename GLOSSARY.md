# Glossary

Short reference for the acronyms and shorthand used throughout `ROADMAP.md`,
`PROMOTED_SIGNALS.md`, and the codebase.

## Returns & risk

| Term | Expansion | Meaning here |
|------|-----------|--------------|
| **CAGR** | Compound Annual Growth Rate | Annualised return: `(final/initial)^(1/years) − 1`. Reported in BTC-numéraire by default (so a HODL-BTC strategy has CAGR = 0%). |
| **DD / MaxDD** | (Maximum) Drawdown | Worst peak-to-trough decline over a curve. **BTC MaxDD** = computed on the BTC-stack curve, not the USD curve. |
| **Calmar** | Calmar ratio | `CAGR / MaxDD`. Higher = better risk-adjusted return. We track this because Sharpe punishes upside volatility too. |
| **Sharpe** | Sharpe ratio | `(mean daily return / σ of daily return) × √365`. Risk-adjusted return, but treats up/down volatility symmetrically. |
| **σ** | sigma | Standard deviation. Used for both daily-return σ and seed-to-seed σ of any metric. |
| **TIM** | Time In Market | Fraction of steps the policy held *any* non-cash position. TIM = 0% means fully cash; 100% means always invested. |
| **BTC stack** | — | Equity measured in BTC, normalised to 1.0 at the start. The project's headline metric: `final_USD_equity / BTC_price`. > 1.0 means "ended with more BTC than I started"; < 1.0 means HODL-BTC beat me. |
| **HODL** | "Hold On for Dear Life" | Buy-and-hold. **HODL-BTC** is the benchmark: its BTC stack is exactly 1.0 forever by definition. |

## Evaluation methodology

| Term | Meaning |
|------|---------|
| **WF** | Walk-Forward. Rolling-window evaluation: train on `train_years` of history, test on the next 6 months, slide 6 months, repeat. Per-window test segments concatenated give a single chained OOS curve. |
| **OOS** | Out-Of-Sample. Data the policy did not see during training. The only honest measure of generalisation. |
| **IS** | In-Sample. Train data. Used only for ceiling diagnostics (E.12 / E.6), not for promotion. |
| **chain / chained** | The OOS curve formed by stitching per-WF-window test segments. |
| **honest selection** | Picking seeds for the ensemble using *only* prior-window performance — no peeking at the test set. Contrasts with "test-set selection" where the ensemble is chosen with knowledge of OOS results (the bias that inflated E.14's headline 1.821 → honest 1.209). |

## Assets

| Symbol | Asset |
|--------|-------|
| **BTC** | Bitcoin — the numéraire (unit of account) |
| **ETH** | Ethereum |
| **SOL** | Solana (added in E.10, central to E.14/E.17) |
| **BNB** | Binance Coin (tried in E.15, hurt the policy) |
| **XRP / DOGE** | Ripple / Dogecoin (tried in E.22, hurt the policy) |

## RL / ML

| Term | Expansion | Meaning here |
|------|-----------|--------------|
| **RL** | Reinforcement Learning | Family of methods that learn a policy from reward-driven trial and error. |
| **PPO** | Proximal Policy Optimization | The default on-policy RL algorithm used. Implementation: `stable_baselines3.PPO`. |
| **SAC** | Soft Actor-Critic | Off-policy RL with a replay buffer. Used in Phase C; supports continuous actions only. |
| **RecurrentPPO** | — | PPO with an LSTM policy head. From `sb3_contrib`. The E.13/E.14/E.17 winner. |
| **LSTM** | Long Short-Term Memory | Recurrent neural network unit that carries hidden state across timesteps — gives the policy memory of recent regime context. |
| **MLP** | Multi-Layer Perceptron | Plain feed-forward neural network. PPO and SAC default to this; "net=[16]" etc. refers to its hidden layer sizes. |
| **SB3** | Stable-Baselines3 | The RL library we use. `sb3-contrib` is its companion package containing experimental algorithms like RecurrentPPO. |
| **seed** | random seed | Integer that determines all RNG. We train 10–20 seeds per experiment because the same recipe lands in different basins of the loss landscape depending on initialisation. |

## Decision cadence & policy parameters

| Term | Meaning |
|------|---------|
| **N / decision_freq** | Number of calendar days between policy decisions. `N=30` ≈ monthly rebalance; `N=7` weekly; `N=1` daily. |
| **discrete / Discrete(N+1)** | Action space is a single integer in `{0, 1, …, N}`. For 3-asset BTC/ETH/SOL: `0=all-BTC, 1=all-ETH, 2=all-SOL, 3=all-cash`. |
| **λ (lambda)** | Coefficient on a reward-shaping penalty term. `--dd-penalty-lambda 0.15` (E.17) means each step's reward gets `−0.15 × current_BTC_drawdown` added. |
| **DD-penalty** | Drawdown-aware reward shaping. Reward = `log(BTC_eq_t / BTC_eq_{t-1}) − λ·current_BTC_drawdown`. The change introduced in E.17. |
| **train-years** | Length of the training window in each WF fold. Default 2; E.8b/E.14/E.17 use 4. |

## Technical indicators (stockstats names)

| Name | Expansion / quick meaning |
|------|---------------------------|
| **MACD** | Moving Average Convergence Divergence — momentum |
| **Bollinger (boll_ub / boll_lb)** | Upper / lower Bollinger Bands — price-vs-volatility envelope |
| **RSI-30** | 30-period Relative Strength Index — overbought/oversold oscillator |
| **CCI-30** | 30-period Commodity Channel Index — deviation from typical price |
| **DX-30** | 30-period Directional Index — trend strength |
| **SMA-30 / SMA-60** | 30 / 60-period Simple Moving Average |
| **ATH** | All-Time High |
| **dd_from_90_ath** | Current price as a fraction below the rolling 90-day ATH (0 at ATH, negative below) |
| **regime_50sma** | `sign(close − 50-day SMA)` — { -1, 0, +1 } regime classifier |
| **eth_btc_log** | `log(ETH_price / BTC_price)` — cross-asset relative-value feature |
| **eth_btc_mom_30** | 30-day change in `eth_btc_log` — relative-momentum feature |

## Project naming

| Term | Meaning |
|------|---------|
| **E.X / Phase E.X** | Experiment identifier in `ROADMAP.md`. Numbered roughly in order of execution. E.g., E.14 = "RecurrentPPO + 3-asset"; E.17 = "E.14 + DD-penalty reward". |
| **`exp_<id>`** | Subdirectory under `trained_models/finrl_x/` holding all artifacts for one experiment (per-window weights, per-seed walkforward JSON, etc.). |
| **promoted** | Experiment that meets the promotion rule (improves ≥ 2 of {BTC stack, BTC-MaxDD, Trades/yr} without hurting the third more than its noise band). Promoted policies land in `PROMOTED_SIGNALS.md`. |
| **canonical / ship-ready** | The current top-of-`PROMOTED_SIGNALS.md` recipe. If you're deploying, use this. |
