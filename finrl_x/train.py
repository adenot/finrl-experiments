"""Train a PPO/SAC/RecurrentPPO agent on BTC/ETH — FinRL-X-style (weight-centric allocator)."""

import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from sb3_contrib import RecurrentPPO, QRDQN

from finrl_x.env_weight import WeightCryptoEnv
from shared.data_utils import (
    load_data, df_to_arrays, split_data, btc_column_index, get_indicators,
)
from shared.runs import run_dir
from shared.walkforward import iter_windows

VERSION = "finrl_x"
# E.29 — QRDQN is a *distributional* discrete value method (sb3-contrib): it learns
# the full return-quantile distribution and acts on it, vs PPO/SAC's scalar value.
# Discrete-only, feedforward (no LSTM). Reward stays pure btc_log; the risk
# preference becomes a post-hoc CVaR knob on the trained model, not a reward tax.
ALGO_CLASSES = {"ppo": PPO, "sac": SAC, "qrdqn": QRDQN}

# Model file name used on disk for a given algo + recurrent flag. Backtest must
# load the same suffix; promoted signals (E.14) use "recurrent_ppo".
def model_filename(algo: str, recurrent: bool) -> str:
    return "recurrent_ppo" if recurrent else f"{algo}_btc_eth"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp", type=str, default=None)
    p.add_argument("--total-timesteps", type=int, default=100_000)
    p.add_argument("--decision-freq", type=int, default=1,
                   help="Days held per env.step (1 = daily, 7 = weekly). "
                        "Macro-step cadence for swing-style decisions.")
    p.add_argument("--algo", choices=list(ALGO_CLASSES.keys()), default="ppo",
                   help="RL algorithm. Both PPO and SAC produce continuous-action "
                        "policies for the same env; SAC is off-policy + replay-buffer.")
    p.add_argument("--walkforward", action="store_true",
                   help="Train one model per walk-forward window. Requires --exp.")
    p.add_argument("--trade-penalty-lambda", type=float, default=0.0,
                   help="E.2 — penalty added to reward as -λ × turnover_fraction. "
                        "0 disables (default). λ≈0.02 means a full BTC↔ETH swap "
                        "(turnover_fraction≈2) costs 0.04 of log-return reward.")
    p.add_argument("--discrete", action="store_true",
                   help="E.4 — use Discrete(3) action space {all-BTC, all-ETH, all-cash}. "
                        "Forces PPO (SAC does not support discrete actions in SB3).")
    p.add_argument("--no-cash", action="store_true",
                   help="E.24c — drop the cash action (discrete only): Discrete(N) over "
                        "assets, always fully invested. De-risk = hold BTC, not cash.")
    p.add_argument("--net-arch", type=str, default=None,
                   help="E.7 — policy network hidden layer sizes as comma-separated ints, "
                        "e.g. '32' or '16,16'. Default uses SB3 MlpPolicy default (2×64).")
    p.add_argument("--train-years", type=int, default=2,
                   help="E.8 — years of training data per WF fold. Default 2.")
    p.add_argument("--data-path", type=str, default=None,
                   help="E.10 — override default dataset CSV path (e.g., 3-asset dataset).")
    p.add_argument("--recurrent", action="store_true",
                   help="E.13/E.14 — use RecurrentPPO (LSTM policy) instead of PPO. "
                        "Provides time-series inductive bias. Saves as 'recurrent_ppo.zip' "
                        "(rather than 'ppo_btc_eth.zip'); backtest must match.")
    p.add_argument("--lstm-hidden", type=int, default=16,
                   help="LSTM hidden size for --recurrent. Default 16 (E.14 winner).")
    p.add_argument("--reward-mode", choices=["btc_log", "dsr", "btc_log_dd"],
                   default="btc_log",
                   help="E.16/E.17 — reward shaping. 'btc_log' (default, E.14 baseline), "
                        "'dsr' (differential Sharpe on BTC-eq returns), "
                        "'btc_log_dd' (btc_log minus λ×current BTC drawdown).")
    p.add_argument("--dsr-eta", type=float, default=0.04,
                   help="E.16 — DSR EMA learning rate (≈1/episode-length). Default 0.04.")
    p.add_argument("--dd-penalty-lambda", type=float, default=0.0,
                   help="E.17 — drawdown penalty weight for reward-mode btc_log_dd.")
    p.add_argument("--dd-threshold", type=float, default=0.0,
                   help="E.19 — only penalise drawdown beyond this fraction (e.g. 0.15). "
                        "0 = penalise all DD (E.17 behavior).")
    p.add_argument("--regret-lambda", type=float, default=0.0,
                   help="E.33 — regret-vs-best-asset penalty weight μ. Subtracts "
                        "μ×(best single-choice BTC-eq log return − held log return) "
                        "per macro-step. Composable with any reward mode. 0 = off (E.17).")
    p.add_argument("--ent-coef", type=float, default=0.0,
                   help="E.26 — PPO/RecurrentPPO entropy coefficient. >0 regularises "
                        "the policy against overfitting the training regime. 0 = E.17.")
    p.add_argument("--augment-bootstrap", type=int, default=0,
                   help="E.28 — train on K stationary-block-bootstrap reorderings of "
                        "the TRAIN window (0 = off). Each episode samples one path; "
                        "eval/backtest stay on real OOS data. Attacks ordering-overfit.")
    p.add_argument("--bootstrap-block-mean", type=int, default=40,
                   help="E.28 — mean block length (days) for the stationary bootstrap. "
                        "Default 40 (> decision_freq 30, so most macro-steps stay "
                        "within a real contiguous block).")
    p.add_argument("--expanding", action="store_true",
                   help="E.27 — expanding-window WF: train each fold on ALL history "
                        "from the first date (not a fixed --train-years window). Same "
                        "test schedule as the fixed run, so directly comparable.")
    return p.parse_args()


def _build_model(algo: str, env, seed: int, net_arch: list[int] | None = None,
                 recurrent: bool = False, lstm_hidden: int = 16,
                 ent_coef: float = 0.0):
    policy_kwargs = {"net_arch": net_arch} if net_arch else None
    if recurrent:
        # RecurrentPPO is the E.14 winning architecture. LSTM hidden state
        # carries within-episode regime memory. net_arch=[] = no MLP head
        # after LSTM, only the LSTM output → action logits.
        # E.26 — ent_coef>0 adds an entropy bonus to the loss, keeping the policy
        # stochastic/exploratory. Standard RL regularizer against overfitting the
        # training regime (and it damps across-seed variance — the failure mode of
        # the 3yr/2023–26 crowd vote). Default 0.0 reproduces E.17 exactly.
        if algo != "ppo":
            raise SystemExit("--recurrent requires --algo ppo")
        return RecurrentPPO(
            "MlpLstmPolicy", env,
            learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
            gamma=0.99, ent_coef=ent_coef,
            policy_kwargs={
                "lstm_hidden_size": lstm_hidden,
                "n_lstm_layers": 1,
                "net_arch": net_arch if net_arch is not None else [],
            },
            verbose=1, seed=seed,
        )
    if algo == "qrdqn":
        # E.29 — distributional critic. n_quantiles=25 gives 25 regression targets
        # per transition (vs 1 scalar TD target) — the one untried lever against
        # data scarcity that is not "more features". Small buffer + low
        # learning_starts suit the ~48-macro-step episodes on this slow box.
        qr_kwargs = {"n_quantiles": 25, "net_arch": net_arch if net_arch else [16]}
        return QRDQN(
            "MlpPolicy", env,
            learning_rate=3e-4,
            buffer_size=5_000,
            learning_starts=200,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            target_update_interval=200,
            exploration_fraction=0.2,
            exploration_final_eps=0.05,
            policy_kwargs=qr_kwargs,
            verbose=1, seed=seed,
        )
    if algo == "sac":
        return SAC(
            "MlpPolicy", env,
            learning_rate=3e-4,
            buffer_size=100_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=policy_kwargs,
            verbose=1, seed=seed,
        )
    return PPO(
        "MlpPolicy", env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, ent_coef=ent_coef, policy_kwargs=policy_kwargs,
        verbose=1, seed=seed,
    )


def _train_one_window(train_df: pd.DataFrame, test_df: pd.DataFrame,
                      out_dir: Path, seed: int, total_timesteps: int,
                      tag: str, decision_freq: int = 1, algo: str = "ppo",
                      trade_penalty_lambda: float = 0.0,
                      discrete: bool = False,
                      net_arch: list[int] | None = None,
                      recurrent: bool = False,
                      lstm_hidden: int = 16,
                      btc_index: int = 0,
                      reward_mode: str = "btc_log",
                      dsr_eta: float = 0.04,
                      dd_penalty_lambda: float = 0.0,
                      dd_threshold: float = 0.0,
                      no_cash: bool = False,
                      ent_coef: float = 0.0,
                      augment_bootstrap: int = 0,
                      bootstrap_block_mean: int = 40,
                      regret_lambda: float = 0.0,
                      window: int = 0) -> None:
    inds = get_indicators(train_df)
    train_price, train_tech = df_to_arrays(train_df, inds)
    test_price, test_tech = df_to_arrays(test_df, inds)

    train_config = {"price_array": train_price, "tech_array": train_tech,
                    "btc_index": btc_index}
    # E.28 — generate (and cache per window) a bank of bootstrapped regime
    # orderings. Cache lives at the window level so all model seeds reuse one
    # bank (clean one-variable comparison); the bootstrap RNG is seeded per
    # window, not per model seed, so the bank is identical across seeds.
    if augment_bootstrap > 0:
        from data.bootstrap_paths import load_or_make_paths
        cache = out_dir.parent / f"bootstrap_K{augment_bootstrap}_B{bootstrap_block_mean}.npz"
        print(f"[FinRL-X] {tag}: E.28 bootstrap augment — {augment_bootstrap} paths "
              f"(block≈{bootstrap_block_mean}d), cache={cache.name}")
        train_config["resample_paths"] = load_or_make_paths(
            train_df, augment_bootstrap, bootstrap_block_mean,
            seed=1000 + window, cache=cache)

    train_env = WeightCryptoEnv(
        config=train_config,
        lookback=1, initial_capital=1_000_000,
        buy_cost_pct=0.001, sell_cost_pct=0.001,
        decision_freq=decision_freq,
        trade_penalty_lambda=trade_penalty_lambda,
        discrete=discrete,
        reward_mode=reward_mode,
        dsr_eta=dsr_eta,
        dd_penalty_lambda=dd_penalty_lambda,
        dd_threshold=dd_threshold,
        no_cash=no_cash,
        regret_lambda=regret_lambda,
    )
    train_env.reset(seed=seed)

    eval_env = WeightCryptoEnv(
        config={
            "price_array": test_price,
            "tech_array": test_tech,
            "tech_scale": train_env.tech_scale,
            "btc_index": btc_index,
        },
        lookback=1, initial_capital=1_000_000,
        buy_cost_pct=0.001, sell_cost_pct=0.001,
        decision_freq=decision_freq,
        trade_penalty_lambda=trade_penalty_lambda,
        discrete=discrete,
        reward_mode=reward_mode,
        dsr_eta=dsr_eta,
        dd_penalty_lambda=dd_penalty_lambda,
        dd_threshold=dd_threshold,
        no_cash=no_cash,
        regret_lambda=regret_lambda,
    )
    eval_env.reset(seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)

    # EvalCallback with RecurrentPPO requires an envelope around eval_env that
    # carries LSTM state correctly. The default callback does not — skip it for
    # recurrent runs (we still save the final model below).
    eval_callback = None
    if not recurrent:
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=str(out_dir),
            log_path=str(out_dir / "logs"),
            eval_freq=10_000,
            deterministic=True,
            render=False,
        )

    model = _build_model(algo, train_env, seed, net_arch=net_arch,
                         recurrent=recurrent, lstm_hidden=lstm_hidden,
                         ent_coef=ent_coef)

    algo_tag = f"recurrent_ppo(h={lstm_hidden})" if recurrent else algo
    print(f"[FinRL-X] {tag}: algo={algo_tag} training on {train_price.shape[0]} timesteps"
          f" (decision_freq={decision_freq}, net_arch={net_arch})...")
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    fname = model_filename(algo, recurrent)
    model.save(str(out_dir / fname))
    print(f"  saved → {out_dir / fname}.zip")


def train(seed: int = 0, exp: str | None = None,
          total_timesteps: int = 100_000, walkforward: bool = False,
          decision_freq: int = 1, algo: str = "ppo",
          trade_penalty_lambda: float = 0.0,
          discrete: bool = False,
          net_arch: list[int] | None = None,
          train_years: int = 2,
          data_path: str | None = None,
          recurrent: bool = False,
          lstm_hidden: int = 16,
          reward_mode: str = "btc_log",
          dsr_eta: float = 0.04,
          dd_penalty_lambda: float = 0.0,
          dd_threshold: float = 0.0,
          no_cash: bool = False,
          ent_coef: float = 0.0,
          augment_bootstrap: int = 0,
          bootstrap_block_mean: int = 40,
          expanding: bool = False,
          regret_lambda: float = 0.0) -> None:
    if discrete and algo not in ("ppo", "qrdqn"):
        raise SystemExit("--discrete requires --algo ppo or qrdqn (SAC is continuous-only)")
    if algo == "qrdqn" and not discrete:
        raise SystemExit("--algo qrdqn requires --discrete (QR-DQN is a discrete value method)")
    if algo == "qrdqn" and recurrent:
        raise SystemExit("--algo qrdqn does not support --recurrent (it is feedforward)")
    df = load_data(data_path) if data_path else load_data()
    btc_index = btc_column_index(df)

    if walkforward:
        if exp is None:
            raise SystemExit("--walkforward requires --exp")
        for w, (tr, te) in enumerate(iter_windows(df, train_years=train_years,
                                                  expanding=expanding)):
            out_dir = run_dir(VERSION, exp=exp, window=w, seed=seed)
            tag = f"exp={exp} window={w} seed={seed}"
            _train_one_window(tr, te, out_dir, seed, total_timesteps, tag,
                              decision_freq=decision_freq, algo=algo,
                              trade_penalty_lambda=trade_penalty_lambda,
                              discrete=discrete,
                              net_arch=net_arch,
                              recurrent=recurrent,
                              lstm_hidden=lstm_hidden,
                              btc_index=btc_index,
                              reward_mode=reward_mode,
                              dsr_eta=dsr_eta,
                              dd_penalty_lambda=dd_penalty_lambda,
                              dd_threshold=dd_threshold,
                              no_cash=no_cash,
                              ent_coef=ent_coef,
                              augment_bootstrap=augment_bootstrap,
                              bootstrap_block_mean=bootstrap_block_mean,
                              regret_lambda=regret_lambda,
                              window=w)
        return

    train_df, test_df = split_data(df)
    out_dir = run_dir(VERSION, exp=exp, seed=seed if exp else None)
    tag = f"exp={exp} seed={seed}" if exp else "baseline"
    _train_one_window(train_df, test_df, out_dir, seed, total_timesteps, tag,
                      decision_freq=decision_freq, algo=algo,
                      trade_penalty_lambda=trade_penalty_lambda,
                      discrete=discrete,
                      net_arch=net_arch,
                      recurrent=recurrent,
                      lstm_hidden=lstm_hidden,
                      btc_index=btc_index,
                      reward_mode=reward_mode,
                      dsr_eta=dsr_eta,
                      dd_penalty_lambda=dd_penalty_lambda,
                      dd_threshold=dd_threshold,
                      regret_lambda=regret_lambda)


def main():
    args = parse_args()
    net_arch = [int(x) for x in args.net_arch.split(",")] if args.net_arch else None
    train(seed=args.seed, exp=args.exp,
          total_timesteps=args.total_timesteps,
          walkforward=args.walkforward,
          decision_freq=args.decision_freq,
          algo=args.algo,
          trade_penalty_lambda=args.trade_penalty_lambda,
          discrete=args.discrete,
          net_arch=net_arch,
          train_years=args.train_years,
          data_path=args.data_path,
          recurrent=args.recurrent,
          lstm_hidden=args.lstm_hidden,
          reward_mode=args.reward_mode,
          dsr_eta=args.dsr_eta,
          dd_penalty_lambda=args.dd_penalty_lambda,
          dd_threshold=args.dd_threshold,
          no_cash=args.no_cash,
          ent_coef=args.ent_coef,
          augment_bootstrap=args.augment_bootstrap,
          bootstrap_block_mean=args.bootstrap_block_mean,
          expanding=args.expanding,
          regret_lambda=args.regret_lambda)


if __name__ == "__main__":
    main()
