"""WeightCryptoEnv — FinRL-X-style weight-centric trading environment.

The agent emits a raw action vector in [-1, 1]^N. We append an implicit
zero logit for the cash slot and softmax to obtain a target weight
simplex w = (w_1, ..., w_N, w_cash) with sum=1 and all weights in [0, 1].

Each step the executor rebalances the portfolio toward the target weights
at the current close, charging proportional transaction costs on the
notional traded. This mirrors FinRL-X's weight-centric architecture: the
policy expresses *desired allocation*, not trade quantities — execution
is a pure function of (current state, target weights).

Reward is the per-macro-step log return of the **BTC-equivalent** stack
(`equity_USD / BTC_price`). Aligned with the project goal of growing a
BTC stack. Holding BTC ⇒ 0 reward, holding ETH > BTC ⇒ positive, holding
cash through a BTC drawdown ⇒ positive. The cumulative sum of these
rewards equals `log(final_BTC_eq / initial_BTC_eq)` — the headline
metric for any A.1+ experiment.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class WeightCryptoEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        config: dict,
        lookback: int = 1,
        initial_capital: float = 1e6,
        buy_cost_pct: float = 1e-3,
        sell_cost_pct: float = 1e-3,
        reward_scaling: float = 1.0,
        decision_freq: int = 1,
        trade_penalty_lambda: float = 0.0,
        discrete: bool = False,
        reward_mode: str = "btc_log",
        dsr_eta: float = 0.04,
        dd_penalty_lambda: float = 0.0,
        dd_threshold: float = 0.0,
        no_cash: bool = False,
        regret_lambda: float = 0.0,
    ):
        super().__init__()
        self.lookback = lookback
        self.initial_cash = initial_capital
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self.reward_scaling = reward_scaling
        # Macro-step cadence: policy decides every `decision_freq` days and
        # holds the position over the intervening days. decision_freq=1 is
        # the original daily-rebalance behavior.
        self.decision_freq = max(1, int(decision_freq))
        # E.2 — explicit per-step trade penalty in reward. Subtracts
        # λ × turnover_fraction from the BTC log-return reward, where
        # turnover_fraction = total_notional_traded / pre_step_equity.
        # A full BTC↔ETH swap has turnover_fraction ≈ 2.0.
        self.trade_penalty_lambda = float(trade_penalty_lambda)
        # E.4 — discrete 3-state action mode. When True the action space is
        # Discrete(3): 0=all-BTC, 1=all-non-BTC (ETH for 2-asset), 2=all-cash.
        # Mechanically enforces decisive signal — no partial rebalances.
        self.discrete = bool(discrete)
        # E.24c — drop the cash action. When True (discrete only) the action
        # space is Discrete(N) over assets with NO cash slot, so the policy is
        # always fully invested in one asset. Rationale (E.24a pre-screen): in
        # BTC-numéraire, cash is a directional short-BTC bet that only pays in
        # bears; BTC is the true zero-drawdown safe asset. Removing cash forces
        # the de-risk intent to express as "hold BTC" instead of "hold cash".
        self.no_cash = bool(no_cash)
        # E.16/E.17 — reward shaping for risk-adjusted BTC growth. All modes
        # keep BTC as the numéraire (returns/log-returns are BTC-equivalent).
        #   "btc_log"     : log(btc_eq_t / btc_eq_{t-1})            (E.14 baseline)
        #   "dsr"         : Moody-Saffell differential Sharpe ratio on BTC-eq
        #                   simple returns — per-step contribution to cumulative
        #                   Sharpe, so the policy optimises risk-adjusted growth.
        #   "btc_log_dd"  : btc_log minus dd_penalty_lambda × current BTC-eq
        #                   drawdown — directly penalises holding through DD.
        if reward_mode not in ("btc_log", "dsr", "btc_log_dd"):
            raise ValueError(f"unknown reward_mode: {reward_mode!r}")
        self.reward_mode = reward_mode
        self.dsr_eta = float(dsr_eta)
        self.dd_penalty_lambda = float(dd_penalty_lambda)
        # E.19 — only penalise drawdown *beyond* this threshold, so shallow
        # drawdowns (normal volatility) are free and the penalty concentrates on
        # the deep legs that drive max-drawdown. 0.0 = penalise all DD (E.17).
        self.dd_threshold = float(dd_threshold)
        # E.33 — regret-vs-best-asset penalty, composable with any reward mode
        # (like trade_penalty_lambda). Subtracts λ × (best_logret − held_logret)
        # per macro-step, where best_logret is the BTC-eq log return of the best
        # single choice in {each asset, cash} over the same span. Attacks the
        # credit-assignment hole of the BTC numéraire: holding BTC through a BTC
        # rally earns reward ≈ 0, so the policy gets no positive feedback for the
        # one action that defines the killer windows — regret converts "missed
        # the period's winner" into a direct, symmetric training signal (holding
        # alts in a BTC leg is penalised exactly like holding BTC in an alt leg).
        self.regret_lambda = float(regret_lambda)

        self.price_array = config["price_array"]
        self.tech_array = config["tech_array"]
        self.crypto_num = self.price_array.shape[1]
        self.max_step = self.price_array.shape[0] - lookback - 1

        # E.28 — optional bootstrap path bank for training-time regime
        # augmentation. Each entry is a (price_array, tech_array) pair the SAME
        # shape as the base arrays; reset() swaps one in so every episode trains
        # on a different stationary-block-bootstrap reordering of the real train
        # window. The eval/backtest env never receives paths (real OOS only), and
        # tech_scale stays fit on the real train split (set below, never
        # recomputed on reset), so this is a pure training-data-diversity change.
        self._resample_paths = config.get("resample_paths")

        # BTC-numéraire reward: index of BTC's column in price_array.
        # df_to_arrays sorts tickers alphabetically → BTC is index 0 by default.
        self.btc_index = int(config.get("btc_index", 0))

        self.tech_scale = config.get("tech_scale")
        if self.tech_scale is None:
            scale = np.max(np.abs(self.tech_array), axis=0)
            self.tech_scale = np.where(scale > 1e-6, scale, 1.0)

        # State = [cash_w, asset_w_1..N, tech * lookback]
        self.state_dim = 1 + self.crypto_num + self.tech_array.shape[1] * lookback
        self.action_dim = self.crypto_num

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        if self.discrete:
            # N+1 actions: all-in for each asset i ∈ [0, N), plus all-cash.
            # Action N = cash. For 2 assets this is {0: all-BTC, 1: all-ETH, 2: cash}.
            # E.24c no_cash: drop the cash slot → Discrete(N), always invested.
            n_discrete = self.crypto_num if self.no_cash else self.crypto_num + 1
            self.action_space = spaces.Discrete(n_discrete)
        else:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
            )

        self._reset_state()

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # E.28 — pick a fresh bootstrapped regime ordering for this episode.
        # tech_scale was fit once on the real train split in __init__ and is not
        # touched here, so all paths are normalised identically. Paths share the
        # base shape, so state_dim / action_dim are unchanged.
        if self._resample_paths:
            i = int(self.np_random.integers(len(self._resample_paths)))
            self.price_array, self.tech_array = self._resample_paths[i]
            self.max_step = self.price_array.shape[0] - self.lookback - 1
        self._reset_state()
        return self._get_state(), {}

    def step(self, action):
        # Advance to the decision bar and rebalance against its prices.
        self.time += 1
        price = self.price_array[self.time]

        target_w = self._action_to_weights(action)  # asset weights only
        pre_step_equity = float(self.total_asset)
        pre_btc_eq = float(self.btc_eq)
        total_value = self.cash + float((self.stocks * price).sum())
        if total_value <= 0:
            self.episode_return = 0.0
            return self._get_state(), 0.0, True, False, {"bankrupt": True}

        pre_stocks = self.stocks.copy()

        target_dollars = target_w * total_value
        current_dollars = self.stocks * price
        delta = target_dollars - current_dollars

        # Sell first (frees cash), then buy.
        for i in np.where(delta < 0)[0]:
            if price[i] > 0:
                sell_qty = min(self.stocks[i], -delta[i] / price[i])
                self.stocks[i] -= sell_qty
                self.cash += price[i] * sell_qty * (1 - self.sell_cost_pct)

        for i in np.where(delta > 0)[0]:
            if price[i] > 0:
                # Cap by available cash net of fee.
                max_buy_dollars = self.cash / (1 + self.buy_cost_pct)
                buy_dollars = min(delta[i], max_buy_dollars)
                if buy_dollars <= 0:
                    continue
                buy_qty = buy_dollars / price[i]
                self.stocks[i] += buy_qty
                self.cash -= buy_dollars * (1 + self.buy_cost_pct)

        # Trade-instrumentation: turnover and trade-fire happen at the
        # rebalance bar, not on the intermediate hold days.
        delta_notional = np.abs((self.stocks - pre_stocks) * price)
        self.turnover += float(delta_notional.sum())
        if total_value > 0 and float(delta_notional.max()) > 0.005 * total_value:
            self.trade_count += 1

        # Record equity at the rebalance bar before any forward holding.
        post_rebalance_value = self.cash + float((self.stocks * price).sum())
        self.daily_values.append(post_rebalance_value)
        self.btc_daily_values.append(post_rebalance_value / float(price[self.btc_index]))
        if float((self.stocks * price).sum()) > 1e-9:
            self._steps_in_market += 1
        self._steps_total += 1

        # Hold the position for (decision_freq - 1) more daily bars without
        # rebalancing, so the macro-step covers `decision_freq` real days.
        held = 1
        while held < self.decision_freq and self.time < self.max_step:
            self.time += 1
            held += 1
            price = self.price_array[self.time]
            held_value = self.cash + float((self.stocks * price).sum())
            self.daily_values.append(held_value)
            self.btc_daily_values.append(held_value / float(price[self.btc_index]))
            if float((self.stocks * price).sum()) > 1e-9:
                self._steps_in_market += 1
            self._steps_total += 1

        new_value = self.cash + float((self.stocks * price).sum())
        new_btc_eq = new_value / float(price[self.btc_index])
        # BTC-numéraire log-return reward over the macro-step. Compounding-friendly,
        # scale-invariant, and aligned with the project goal (grow the BTC stack).
        # Holding BTC ⇒ 0 reward (correct baseline). Holding ETH while ETH > BTC
        # ⇒ positive. Holding cash while BTC drops ⇒ positive.
        log_ret = float(np.log(max(new_btc_eq, 1e-12) / max(pre_btc_eq, 1e-12)))
        if self.reward_mode == "dsr":
            # Differential Sharpe ratio on BTC-eq simple returns (Moody-Saffell).
            # r_t is the macro-step BTC-eq return; A,B are EMA estimates of its
            # 1st/2nd moment. D_t is r_t's marginal effect on the running Sharpe.
            #
            # Numerical stability (root-cause fix, not a patch): the raw formula
            # divides by var^1.5, which explodes when the EMA variance is near
            # zero — exactly the regime in the first few macro-steps of every
            # episode (B≈A²). Unbounded, this produced rewards up to ~5e7 and a
            # value_loss of ~3e6 that swamped the LSTM gradients. Three guards:
            #   (1) warm-up — emit the log-return for the first DSR_WARMUP steps
            #       while A,B accumulate, so the degenerate near-zero-var region
            #       never reaches the policy;
            #   (2) variance floor DSR_VAR_FLOOR=1e-2 — healthy monthly-crypto
            #       variance is ≈0.04 (so the floor never binds in-regime and
            #       D_t stays O(1)); it only caps the degenerate low-var blow-up;
            #   (3) a final clip to ±DSR_CLIP as a hard safety net.
            DSR_WARMUP, DSR_VAR_FLOOR, DSR_CLIP = 2, 1e-2, 5.0
            r_t = float(new_btc_eq / max(pre_btc_eq, 1e-12) - 1.0)
            eta = self.dsr_eta
            dA = r_t - self._dsr_A
            dB = r_t * r_t - self._dsr_B
            var = max(self._dsr_B - self._dsr_A * self._dsr_A, DSR_VAR_FLOOR)
            if self._dsr_steps >= DSR_WARMUP:
                d_t = (self._dsr_B * dA - 0.5 * self._dsr_A * dB) / (var ** 1.5)
                reward = float(np.clip(d_t, -DSR_CLIP, DSR_CLIP))
            else:
                # Warm-up: Sharpe estimate not yet meaningful — carry log-return
                # so the early macro-steps still provide signal.
                reward = log_ret
            self._dsr_A += eta * dA
            self._dsr_B += eta * dB
            self._dsr_steps += 1
        elif self.reward_mode == "btc_log_dd":
            self._btc_eq_peak = max(self._btc_eq_peak, new_btc_eq)
            drawdown = 1.0 - new_btc_eq / max(self._btc_eq_peak, 1e-12)
            excess_dd = max(0.0, float(drawdown) - self.dd_threshold)
            reward = log_ret - self.dd_penalty_lambda * excess_dd
        else:  # "btc_log"
            reward = log_ret
        if self.regret_lambda > 0.0:
            # Best single-choice BTC-eq log return over the same span the reward
            # covers: previous macro-step's final bar → this one's final bar.
            # Cash's BTC-eq log return is −btc_logret; asset a's is its own log
            # return minus BTC's. The portfolio is a convex combination, so
            # best ≥ held (fees aside) — clip at 0 for numeric safety.
            start_p = np.maximum(self._last_macro_price, 1e-12)
            end_p = np.maximum(price.astype(np.float64), 1e-12)
            asset_logret = np.log(end_p / start_p)
            btc_logret = float(asset_logret[self.btc_index])
            best_logret = float(np.max(asset_logret - btc_logret))
            if not self.no_cash:  # cash is only an alternative if it's an action
                best_logret = max(best_logret, -btc_logret)
            regret = max(0.0, best_logret - log_ret)
            reward -= self.regret_lambda * regret
        if self.trade_penalty_lambda > 0.0 and pre_step_equity > 0:
            turnover_frac = float(delta_notional.sum()) / pre_step_equity
            reward -= self.trade_penalty_lambda * turnover_frac
        reward *= self.reward_scaling
        self.total_asset = new_value
        self.btc_eq = new_btc_eq
        self.episode_return = self.total_asset / self.initial_cash
        self.time_in_market = self._steps_in_market / max(self._steps_total, 1)
        # E.33 — anchor for the next macro-step's best-alternative comparison.
        self._last_macro_price = np.asarray(price, dtype=np.float64).copy()

        done = self.time >= self.max_step
        info = {}
        if done:
            info = {
                "trades": self.trade_count,
                "turnover": self.turnover,
                "time_in_market": self.time_in_market,
            }
        return self._get_state(), reward, done, False, info

    # ------------------------------------------------------------------
    def _action_to_weights(self, action) -> np.ndarray:
        """Map raw action to a target asset-weight vector.

        Continuous mode: action ∈ [-1,1]^N → softmax with implicit cash logit.
        Discrete mode (E.4 / E.10): action ∈ {0, 1, …, N} → one-hot target weights.
            action == i (i < N): all-in asset i.
            action == N: all-cash (weights all zero).
        For 2 assets {BTC, ETH} this is {0: all-BTC, 1: all-ETH, 2: cash}.
        For 3 assets {BTC, ETH, SOL} this is {0: all-BTC, 1: all-ETH, 2: all-SOL, 3: cash}.

        E.32 — confidence-weighted ensemble execution: in discrete mode a
        length-N float vector is also accepted and executed directly as the
        target asset-weight vector (cash = 1 − sum). Trained policies stay
        discrete; only the ensemble executor aggregates their votes into
        fractional weights. Scalar actions behave exactly as before.
        """
        if self.discrete:
            arr = np.asarray(action)
            if arr.ndim == 1 and arr.size == self.crypto_num:
                w = np.clip(arr.astype(np.float64), 0.0, None)
                total = w.sum()
                if total > 1.0:
                    w = w / total
                return w
            a = int(arr.item())
            weights = np.zeros(self.crypto_num, dtype=np.float64)
            if 0 <= a < self.crypto_num:
                weights[a] = 1.0
            # a == self.crypto_num: all weights stay 0 → all cash.
            return weights

        action = np.asarray(action, dtype=np.float64)
        # Scale up the action range so softmax can produce confident allocations.
        # action ∈ [-1, 1] is too peaky around 0 after softmax (uniform-ish);
        # scaling by 4 gives a useful dynamic range.
        logits = np.concatenate([action * 4.0, [0.0]])
        logits = logits - logits.max()
        w = np.exp(logits)
        w = w / w.sum()
        return w[: self.crypto_num]

    def _reset_state(self):
        self.time = self.lookback - 1
        self.cash = float(self.initial_cash)
        self.stocks = np.zeros(self.crypto_num, dtype=np.float64)
        self.total_asset = self.cash
        self.episode_return = 0.0
        self.trade_count = 0
        self.turnover = 0.0
        self.time_in_market = 0.0
        self._steps_in_market = 0
        self._steps_total = 0
        # Per-day equity trail — one entry per underlying bar the env touches,
        # so downstream Sharpe/MaxDD remain in daily resolution regardless of
        # decision_freq. The opening value seeds the curve.
        self.daily_values = [float(self.initial_cash)]
        # BTC-equivalent stack alongside the USD trail. Reward and backtest
        # consume this directly so the numéraire stays BTC end-to-end.
        start_btc_price = float(self.price_array[self.time, self.btc_index])
        self.btc_eq = float(self.initial_cash) / start_btc_price
        self.btc_daily_values = [self.btc_eq]
        # E.16 DSR online estimators / E.17 drawdown peak — reset per episode.
        self._dsr_A = 0.0
        self._dsr_B = 0.0
        self._dsr_steps = 0
        self._btc_eq_peak = self.btc_eq
        # E.33 — regret anchor starts at the episode's opening bar.
        self._last_macro_price = np.asarray(self.price_array[self.time],
                                            dtype=np.float64).copy()

    def _get_state(self):
        price = self.price_array[self.time]
        total_value = self.cash + float((self.stocks * price).sum())
        if total_value <= 0:
            total_value = 1.0
        cash_w = self.cash / total_value
        asset_w = (self.stocks * price) / total_value

        state = np.hstack(([cash_w], asset_w))
        for i in range(self.lookback):
            tech_i = self.tech_array[self.time - i] / self.tech_scale
            state = np.hstack((state, tech_i))
        return state.astype(np.float32)
