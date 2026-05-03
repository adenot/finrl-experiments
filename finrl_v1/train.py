"""Train a PPO agent on BTC/ETH data — FinRL v1 (units-based action)."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from finrl_v1.env_crypto import CryptoEnv
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from shared.runs import run_dir

VERSION = "finrl_v1"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0,
                   help="RNG seed for PPO + env reset. Default 0.")
    p.add_argument("--exp", type=str, default=None,
                   help="Experiment id. With it, artifacts go to "
                        "trained_models/<version>/exp_<id>/seed_<N>/. "
                        "Without, the baseline layout is preserved.")
    p.add_argument("--total-timesteps", type=int, default=100_000)
    return p.parse_args()


def train(seed: int = 0, exp: str | None = None,
          total_timesteps: int = 100_000) -> Path:
    df = load_data()
    train_df, test_df = split_data(df)

    train_price, train_tech = df_to_arrays(train_df, INDICATORS)
    test_price, test_tech = df_to_arrays(test_df, INDICATORS)

    train_env = CryptoEnv(
        config={"price_array": train_price, "tech_array": train_tech},
        lookback=1,
        initial_capital=1_000_000,
        buy_cost_pct=0.001,
        sell_cost_pct=0.001,
    )
    train_env.reset(seed=seed)

    eval_env = CryptoEnv(
        config={
            "price_array": test_price,
            "tech_array": test_tech,
            "tech_scale": train_env.tech_scale,
        },
        lookback=1,
        initial_capital=1_000_000,
        buy_cost_pct=0.001,
        sell_cost_pct=0.001,
    )
    eval_env.reset(seed=seed)

    out_dir = run_dir(VERSION, exp=exp, seed=seed if exp else None)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(out_dir),
        log_path=str(out_dir / "logs"),
        eval_freq=10_000,
        deterministic=True,
        render=False,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        seed=seed,
    )

    tag = f"exp={exp} seed={seed}" if exp else "baseline"
    print(f"[FinRL v1] {tag}: training on {train_price.shape[0]} timesteps...")
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    model_path = out_dir / "ppo_btc_eth"
    model.save(str(model_path))
    print(f"Done. Model saved to {model_path}.zip")
    return out_dir


def main():
    args = parse_args()
    train(seed=args.seed, exp=args.exp, total_timesteps=args.total_timesteps)


if __name__ == "__main__":
    main()
