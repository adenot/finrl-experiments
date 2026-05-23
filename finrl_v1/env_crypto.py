"""CryptoEnv — single or multi-asset RL trading environment.

Adapted from FinRL's env_multiple_crypto.py with minor cleanup.
Expects config dict with:
    price_array: np.ndarray of shape (timesteps, num_assets)
    tech_array:  np.ndarray of shape (timesteps, num_assets * num_indicators)
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CryptoEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        config: dict,
        lookback: int = 1,
        initial_capital: float = 1e6,
        buy_cost_pct: float = 1e-3,
        sell_cost_pct: float = 1e-3,
        gamma: float = 0.99,
        decision_freq: int = 1,
    ):
        super().__init__()
        self.lookback = lookback
        self.initial_total_asset = initial_capital
        self.initial_cash = initial_capital
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self.gamma = gamma
        # Macro-step cadence: policy decides every `decision_freq` days and
        # holds the resulting position over the intervening days.
        self.decision_freq = max(1, int(decision_freq))

        self.price_array = config["price_array"]
        self.tech_array = config["tech_array"]
        self.crypto_num = self.price_array.shape[1]
        self.max_step = self.price_array.shape[0] - lookback - 1

        # BTC-numéraire reward: index of BTC's column in price_array.
        # df_to_arrays sorts tickers alphabetically → BTC is index 0 by
        # default. Pass an explicit index if the asset order ever changes.
        self.btc_index = int(config.get("btc_index", 0))

        # Per-feature tech scale (fit on train; reused at eval/backtest).
        self.tech_scale = config.get("tech_scale")
        if self.tech_scale is None:
            scale = np.max(np.abs(self.tech_array), axis=0)
            self.tech_scale = np.where(scale > 1e-6, scale, 1.0)

        # Reference price used for stock-fraction normalization in the state.
        self.price_ref = self.price_array[0].copy()

        # Gym spaces
        self.state_dim = 1 + (self.crypto_num + self.tech_array.shape[1]) * lookback
        self.action_dim = self.crypto_num
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )

        self._generate_action_normalizer()
        self._reset_state()

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        return self._get_state(), {}

    def step(self, actions):
        # Advance to the decision bar and trade at its prices.
        self.time += 1
        price = self.price_array[self.time]

        pre_step_total = float(self.total_asset)
        pre_btc_eq = float(self.btc_eq)
        pre_stocks = self.stocks.copy()

        # Scale actions
        scaled = actions * self.action_norm_vector

        # Sell first
        for i in np.where(scaled < 0)[0]:
            if price[i] > 0:
                sell_qty = min(self.stocks[i], -scaled[i])
                self.stocks[i] -= sell_qty
                self.cash += price[i] * sell_qty * (1 - self.sell_cost_pct)

        # Then buy
        for i in np.where(scaled > 0)[0]:
            if price[i] > 0:
                buy_qty = min(
                    self.cash // (price[i] * (1 + self.buy_cost_pct)), scaled[i]
                )
                self.stocks[i] += buy_qty
                self.cash -= price[i] * buy_qty * (1 + self.buy_cost_pct)

        # Trade-instrumentation captured at the rebalance bar.
        delta_notional = np.abs((self.stocks - pre_stocks) * price)
        self.turnover += float(delta_notional.sum())
        if pre_step_total > 0 and float(delta_notional.max()) > 0.005 * pre_step_total:
            self.trade_count += 1

        post_rebalance_value = float(self.cash + (self.stocks * price).sum())
        self.daily_values.append(post_rebalance_value)
        post_rebalance_btc_eq = post_rebalance_value / float(price[self.btc_index])
        self.btc_daily_values.append(post_rebalance_btc_eq)
        if float((self.stocks * price).sum()) > 1e-9:
            self._steps_in_market += 1
        self._steps_total += 1

        # Hold the position for the remaining (decision_freq - 1) days.
        held = 1
        while held < self.decision_freq and self.time < self.max_step:
            self.time += 1
            held += 1
            price = self.price_array[self.time]
            held_value = float(self.cash + (self.stocks * price).sum())
            self.daily_values.append(held_value)
            self.btc_daily_values.append(held_value / float(price[self.btc_index]))
            if float((self.stocks * price).sum()) > 1e-9:
                self._steps_in_market += 1
            self._steps_total += 1

        done = self.time >= self.max_step
        next_total = float(self.cash + (self.stocks * price).sum())
        next_btc_eq = next_total / float(price[self.btc_index])
        # BTC-numéraire reward: log-return on the BTC-equivalent stack over the
        # full macro-step. Holding BTC ⇒ 0 reward (correct baseline). Holding
        # ETH while ETH > BTC ⇒ positive. Holding cash while BTC drops ⇒ positive.
        reward = float(np.log(max(next_btc_eq, 1e-12) / max(pre_btc_eq, 1e-12)))
        self.total_asset = next_total
        self.btc_eq = next_btc_eq
        self.gamma_return = self.gamma_return * self.gamma + reward
        self.cumu_return = self.total_asset / self.initial_cash
        self.time_in_market = self._steps_in_market / max(self._steps_total, 1)

        if done:
            reward = self.gamma_return
            self.episode_return = self.total_asset / self.initial_cash

        info = {}
        if done:
            info = {
                "trades": self.trade_count,
                "turnover": self.turnover,
                "time_in_market": self.time_in_market,
            }
        return self._get_state(), reward, done, False, info

    # ------------------------------------------------------------------
    def _reset_state(self):
        self.time = self.lookback - 1
        self.cash = self.initial_cash
        self.stocks = np.zeros(self.crypto_num, dtype=np.float32)
        self.total_asset = self.cash
        self.episode_return = 0.0
        self.gamma_return = 0.0
        self.trade_count = 0
        self.turnover = 0.0
        self.time_in_market = 0.0
        self._steps_in_market = 0
        self._steps_total = 0
        # Per-day equity trail — one entry per underlying bar the env touches,
        # so Sharpe/MaxDD computed downstream stay in daily resolution even
        # when decision_freq > 1.
        self.daily_values = [float(self.initial_cash)]
        # BTC-equivalent stack at the start: capital / BTC price at t0. The
        # trail is normalised at backtest time (analyze_btc / btc_metrics)
        # rather than here, so reward computation can use absolute BTC.
        start_btc_price = float(self.price_array[self.time, self.btc_index])
        self.btc_eq = float(self.initial_cash) / start_btc_price
        self.btc_daily_values = [self.btc_eq]

    def _get_state(self):
        # Normalize relative to capital and fitted tech scale so the policy
        # sees inputs at unit-ish magnitude regardless of asset price level.
        invested_frac = self.stocks * self.price_ref / self.initial_cash
        state = np.hstack((self.cash / self.initial_cash, invested_frac))
        for i in range(self.lookback):
            tech_i = self.tech_array[self.time - i] / self.tech_scale
            state = np.hstack((state, tech_i)).astype(np.float32)
        return state

    def _generate_action_normalizer(self):
        # |action|=1 corresponds to trading ~10% of initial capital per asset,
        # so a fully invested portfolio sits around |action|≈10 (well within
        # the tails of a Gaussian policy).
        price_0 = self.price_array[0]
        max_trade_value = self.initial_cash * 0.1 / self.crypto_num
        self.action_norm_vector = max_trade_value / price_0
