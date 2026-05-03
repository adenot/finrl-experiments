"""Train a PPO agent on BTC/ETH data — FinRL v1 (units-based action)."""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from finrl_v1.env_crypto import CryptoEnv
from shared.data_utils import load_data, df_to_arrays, split_data, INDICATORS

MODEL_DIR = "trained_models/finrl_v1"


def main():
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

    # Reuse the train-fit tech scale on the eval env so observations stay
    # on the same scale across train/eval.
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

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=MODEL_DIR,
        log_path=f"{MODEL_DIR}/logs",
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
    )

    print(f"[FinRL v1] Training on {train_price.shape[0]} timesteps of BTC/ETH data...")
    model.learn(total_timesteps=100_000, callback=eval_callback)
    model.save(f"{MODEL_DIR}/ppo_btc_eth")
    print(f"Done. Model saved to {MODEL_DIR}/ppo_btc_eth.zip")


if __name__ == "__main__":
    main()
