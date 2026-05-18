"""Train a PPO agent on BTC/ETH — FinRL-X-style (weight-centric allocator)."""

import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from finrl_x.env_weight import WeightCryptoEnv
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS
from shared.runs import run_dir
from shared.walkforward import iter_windows

VERSION = "finrl_x"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp", type=str, default=None)
    p.add_argument("--total-timesteps", type=int, default=100_000)
    p.add_argument("--decision-freq", type=int, default=1,
                   help="Days held per env.step (1 = daily, 7 = weekly). "
                        "Macro-step cadence for swing-style decisions.")
    p.add_argument("--walkforward", action="store_true",
                   help="Train one model per walk-forward window. Requires --exp.")
    return p.parse_args()


def _train_one_window(train_df: pd.DataFrame, test_df: pd.DataFrame,
                      out_dir: Path, seed: int, total_timesteps: int,
                      tag: str, decision_freq: int = 1) -> None:
    train_price, train_tech = df_to_arrays(train_df, INDICATORS)
    test_price, test_tech = df_to_arrays(test_df, INDICATORS)

    train_env = WeightCryptoEnv(
        config={"price_array": train_price, "tech_array": train_tech},
        lookback=1, initial_capital=1_000_000,
        buy_cost_pct=0.001, sell_cost_pct=0.001,
        decision_freq=decision_freq,
    )
    train_env.reset(seed=seed)

    eval_env = WeightCryptoEnv(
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

    model = PPO(
        "MlpPolicy", train_env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, verbose=1, seed=seed,
    )

    print(f"[FinRL-X] {tag}: training on {train_price.shape[0]} timesteps"
          f" (decision_freq={decision_freq})...")
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    model.save(str(out_dir / "ppo_btc_eth"))
    print(f"  saved → {out_dir / 'ppo_btc_eth'}.zip")


def train(seed: int = 0, exp: str | None = None,
          total_timesteps: int = 100_000, walkforward: bool = False,
          decision_freq: int = 1) -> None:
    df = load_data()

    if walkforward:
        if exp is None:
            raise SystemExit("--walkforward requires --exp")
        for w, (tr, te) in enumerate(iter_windows(df)):
            out_dir = run_dir(VERSION, exp=exp, window=w, seed=seed)
            tag = f"exp={exp} window={w} seed={seed}"
            _train_one_window(tr, te, out_dir, seed, total_timesteps, tag,
                              decision_freq=decision_freq)
        return

    train_df, test_df = split_data(df)
    out_dir = run_dir(VERSION, exp=exp, seed=seed if exp else None)
    tag = f"exp={exp} seed={seed}" if exp else "baseline"
    _train_one_window(train_df, test_df, out_dir, seed, total_timesteps, tag,
                      decision_freq=decision_freq)


def main():
    args = parse_args()
    train(seed=args.seed, exp=args.exp,
          total_timesteps=args.total_timesteps,
          walkforward=args.walkforward,
          decision_freq=args.decision_freq)


if __name__ == "__main__":
    main()
