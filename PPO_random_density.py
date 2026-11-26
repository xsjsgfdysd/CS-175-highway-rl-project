"""Train PPO on a random mix of HighwayEnv traffic densities.

Examples:
    python PPO_random_density.py --timesteps 2048 --model-name ppo_random_smoke
    python PPO_random_density.py --timesteps 50000 --obs-vehicles 5 --model-name ppo_random_5x5_50k
    python PPO_random_density.py --timesteps 50000 --obs-vehicles 10 --model-name ppo_random_10x5_50k

Each episode selects one density uniformly from --densities (default: 0.5 1.0 1.5).
All PPO hyperparameters match PPO.py in the repository.
"""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import gymnasium as gym
import highway_env  # Registers highway-fast-v0.
import numpy as np
from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parent
ENV_NAME = "highway-fast-v0"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"


class RandomDensityWrapper(gym.Wrapper):
    """Select a new traffic density before each episode begins."""

    def __init__(self, env, densities=(0.5, 1.0, 1.5), seed=42):
        super().__init__(env)
        self.densities = tuple(float(d) for d in densities)
        #random number generator
        self.rng = np.random.default_rng(seed)
        self.density_history = []

    def reset(self, *, seed=None, options=None):
        # SB3 passes a seed on its first reset; later auto-resets use seed=None.
        # Re-seeding only when seed is provided makes a run reproducible while
        # still generating a new density on each subsequent episode.
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        #use the random number generator to choose a value among densities
        density = float(self.rng.choice(self.densities))

        # HighwayEnv supports options={"config": {...}} on reset.  Updating
        # this BEFORE the reset ensures newly spawned traffic uses the density.
        reset_options = dict(options) if options is not None else {}
        episode_config = dict(reset_options.get("config", {}))
        episode_config["vehicles_density"] = density
        reset_options["config"] = episode_config

        observation, info = self.env.reset(seed=seed, options=reset_options)
        self.density_history.append(density)
        return observation, info


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PPO with a fresh random traffic density every episode"
    )
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--model-name", default="ppo_random_density")
    parser.add_argument("--obs-vehicles", type=int, default=5,
                        help="Vehicles in Kinematics observation: 5 -> 5x5, 10 -> 10x5")
    parser.add_argument("--densities", type=float, nargs="+", default=[0.5, 1.0, 1.5],
                        help="Densities to sample with equal probability (default: 0.5 1.0 1.5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing an existing saved model")
    args = parser.parse_args()

    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.obs_vehicles <= 0:
        parser.error("--obs-vehicles must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if any(not math.isfinite(d) or d <= 0 for d in args.densities):
        parser.error("Every value in --densities must be positive and finite")
    if len(set(args.densities)) != len(args.densities):
        parser.error("--densities must not contain duplicates")
    if (not args.model_name or args.model_name in (".", "..")
            or Path(args.model_name).name != args.model_name):
        parser.error("--model-name must be a filename, not a folder path")

    filename = (args.model_name if args.model_name.endswith(".zip")
                else f"{args.model_name}.zip")
    if filename == ".zip":
        parser.error("--model-name cannot be just '.zip'")
    args.model_path = MODELS_DIR / filename
    args.log_path = LOGS_DIR / f"{filename[:-4]}_density_schedule.csv"
    if args.model_path.exists() and not args.overwrite:
        parser.error(
            f"Model already exists: {args.model_path}. Choose a different "
            "--model-name, or use --overwrite."
        )
    return args


def main():
    args = parse_args()

    # Keep the baseline environment, reward function, and PPO hyperparameters.
    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": args.obs_vehicles,
        }
    }
    base_env = gym.make(ENV_NAME, config=config)
    env = RandomDensityWrapper(base_env, densities=args.densities, seed=args.seed)

    print(f"Observation shape: {env.observation_space.shape}")
    print(f"Random episode densities: {args.densities}")
    print(f"Training timesteps: {args.timesteps}")

    try:
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=64,
            n_epochs=10,
            gamma=0.8,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            seed=args.seed,
        )
        model.learn(total_timesteps=args.timesteps)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(args.model_path))

        # Save the actual sequence of densities selected at episode resets.
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with args.log_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["episode", "vehicles_density"])
            for episode, density in enumerate(env.density_history, start=1):
                writer.writerow([episode, density])

        counts = Counter(env.density_history)
        print("\nTraining complete!")
        print(f"Model saved to: {args.model_path}")
        print(f"Density schedule saved to: {args.log_path}")
        print(f"Episodes started: {len(env.density_history)}")
        for density in sorted(args.densities):
            print(f"  Density {density:.1f}: {counts[density]} episodes")
    finally:
        env.close()


if __name__ == "__main__":
    main()
