"""Train the baseline PPO agent on the same setup used by DQN.py."""

from pathlib import Path

import gymnasium as gym
import highway_env  # Registers the HighwayEnv environments with Gymnasium
from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parent
ENV_NAME = "highway-fast-v0"
MODEL_PATH = ROOT / "models" / "ppo_baseline"
TOTAL_TIMESTEPS = 20_000


def main():
    # Use the default 5x5 Kinematics observation and discrete actions.
    # Keep the environment unchanged for the first DQN vs PPO comparison.
    env = gym.make(ENV_NAME)

    try:
        model = PPO(
            "MlpPolicy",
            env,
            # PPO has separate policy (pi) and value (vf) networks.
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            learning_rate=3e-4,
            n_steps=1024,       # Collect 1024 steps before each PPO update
            batch_size=64,      # 1024 is divisible by 64
            n_epochs=10,        # Reuse each rollout for 10 optimization passes
            gamma=0.8,          # Match the existing DQN discount factor
            gae_lambda=0.95,    # Advantage estimation parameter
            clip_range=0.2,     # Limit the size of each policy update
            verbose=1,
            seed=42,
        )

        # PPO finishes a complete rollout, so it may exceed 20,000 steps.
        model.learn(total_timesteps=TOTAL_TIMESTEPS)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_PATH)
        print(f"Training complete! Model saved to {MODEL_PATH}.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()
