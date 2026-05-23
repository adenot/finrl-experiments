"""Train a PPO agent on BTC/ETH data — FinRL v1 (units-based action)."""

import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback

from finrl_v1.env_crypto import CryptoEnv
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from shared.runs import run_dir
from shared.walkforward import iter_windows

VERSION = "finrl_v1"
ALGO_CLASSES = {"ppo": PPO, "sac": SAC}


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
                        "policies for the same env; SAC is off-policy + replay-buffer "
                        "and tends to sample-efficiency-win on rare-event tasks.")
    p.add_argument("--walkforward", action="store_true",
                   help="Train one model per walk-forward window. Requires --exp.")
    return p.parse_args()


def _build_model(algo: str, env, seed: int):
    if algo == "sac":
        # Off-policy hyperparams tuned for ~30k–100k timesteps on the small
        # crypto datasets — large replay buffer would waste memory and adds
        # nothing once it exceeds the training trajectory length.
        return SAC(
            "MlpPolicy", env,
            learning_rate=3e-4,
            buffer_size=100_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            verbose=1, seed=seed,
        )
    return PPO(
        "MlpPolicy", env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, verbose=1, seed=seed,
    )


def _train_one_window(train_df: pd.DataFrame, test_df: pd.DataFrame,
                      out_dir: Path, seed: int, total_timesteps: int,
                      tag: str, decision_freq: int = 1, algo: str = "ppo") -> None:
    train_price, train_tech = df_to_arrays(train_df, INDICATORS)
    test_price, test_tech = df_to_arrays(test_df, INDICATORS)

    train_env = CryptoEnv(
        config={"price_array": train_price, "tech_array": train_tech},
        lookback=1, initial_capital=1_000_000,
        buy_cost_pct=0.001, sell_cost_pct=0.001,
        decision_freq=decision_freq,
    )
    train_env.reset(seed=seed)

    eval_env = CryptoEnv(
        config={
            "price_array": test_price,
            "tech_array": test_tech,
            "tech_scale": train_env.tech_scale,
        },
        lookback=1, initial_capital=1_000_000,
        buy_cost_pct=0.001, sell_cost_pct=0.001,
        decision_freq=decision_freq,
    )
    eval_env.reset(seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(out_dir),
        log_path=str(out_dir / "logs"),
        eval_freq=10_000,
        deterministic=True,
        render=False,
    )

    model = _build_model(algo, train_env, seed)

    print(f"[FinRL v1] {tag}: algo={algo} training on {train_price.shape[0]} timesteps"
          f" (decision_freq={decision_freq})...")
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    model.save(str(out_dir / f"{algo}_btc_eth"))
    print(f"  saved → {out_dir / f'{algo}_btc_eth'}.zip")


def train(seed: int = 0, exp: str | None = None,
          total_timesteps: int = 100_000, walkforward: bool = False,
          decision_freq: int = 1, algo: str = "ppo") -> None:
    df = load_data()

    if walkforward:
        if exp is None:
            raise SystemExit("--walkforward requires --exp")
        for w, (tr, te) in enumerate(iter_windows(df)):
            out_dir = run_dir(VERSION, exp=exp, window=w, seed=seed)
            tag = f"exp={exp} window={w} seed={seed}"
            _train_one_window(tr, te, out_dir, seed, total_timesteps, tag,
                              decision_freq=decision_freq, algo=algo)
        return

    train_df, test_df = split_data(df)
    out_dir = run_dir(VERSION, exp=exp, seed=seed if exp else None)
    tag = f"exp={exp} seed={seed}" if exp else "baseline"
    _train_one_window(train_df, test_df, out_dir, seed, total_timesteps, tag,
                      decision_freq=decision_freq, algo=algo)


def main():
    args = parse_args()
    train(seed=args.seed, exp=args.exp,
          total_timesteps=args.total_timesteps,
          walkforward=args.walkforward,
          decision_freq=args.decision_freq,
          algo=args.algo)


if __name__ == "__main__":
    main()
