import argparse
from pathlib import Path

import gymnasium as gym
import highway_env  # Registers HighwayEnv environments with Gymnasium.
from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parent
ENV_NAME = "highway-fast-v0"
MODELS_DIR = ROOT / "models"


def main():
    # argparse reads optional settings from the terminal command used to run
    # PPO.py. It does NOT ask questions or wait for interactive user input.
    # Example: python PPO.py --timesteps 2048 --model-name ppo_smoke
    # Run "python PPO.py --help" to see descriptions of all available options.
    parser = argparse.ArgumentParser(
        description="Train a HighwayEnv PPO agent"
    )

    # --timesteps expects an INTEGER after it (e.g., --timesteps 2048).
    # If omitted, use 20,000 training steps.
    # argparse will report an error if the user enters a non-integer value.
    # Total training iterations = timesteps / n_steps
    parser.add_argument(
        "--timesteps",
        type=int,
        default=20_000,
        help="Number of training steps (default: 20000)",
    )

    # --model-name expects TEXT after it (e.g., --model-name ppo_smoke).
    # If omitted, use "ppo_baseline". The script adds ".zip" if needed.
    # Model files are always saved inside the project's models/ folder.
    parser.add_argument(
        "--model-name",
        default="ppo_baseline",
        help="Saved model filename (default: ppo_baseline.zip)",
    )

    # --overwrite is a FLAG: include it by itself (no True/False afterward).
    # Without the flag: args.overwrite = False (protect existing models).
    # With --overwrite: args.overwrite = True (allow replacing a model).
    # Example: python PPO.py --timesteps 2048 --model-name ppo_smoke --overwrite
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing saved model",
    )

    # Number of vehicles included in the Kinematics observation.
    parser.add_argument(
        "--obs-vehicles",
        type=int,
        default=5,
        help="Number of vehicles in the observation (default: 5)",
    )

    # Read the command-line options and store their values in 'args'.
    # Examples: args.timesteps (int), args.model_name (str),
    #           args.overwrite (bool).
    # Any option not provided in the terminal receives its default value.
    args = parser.parse_args()

    # Reject zero or negative timesteps before setting up the environment.
    # parser.error(...) displays the message and exits the program.
    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")

    if args.obs_vehicles <= 0:
        parser.error("--obs-vehicles must be positive")

    # Only accept a filename, not a directory path. For example:
    #   Valid:   --model-name ppo_smoke
    #   Invalid: --model-name models/ppo_smoke
    # The folder is already selected by MODELS_DIR.
    if Path(args.model_name).name != args.model_name or args.model_name in ("", ".", ".."):
        parser.error("--model-name must be a filename, not a folder path")

    # Make sure the filename ends with .zip exactly once:
    #   ppo_smoke     -> ppo_smoke.zip
    #   ppo_smoke.zip -> ppo_smoke.zip
    filename = args.model_name if args.model_name.endswith(".zip") else f"{args.model_name}.zip"

    # '/' joins paths here
    # Example: <project folder>/models/ppo_smoke.zip
    model_path = MODELS_DIR / filename

    # If the file already exists, stop BEFORE training unless the user
    # explicitly included --overwrite. Otherwise, a long training run
    # could accidentally replace a previously saved model.
    if model_path.exists() and not args.overwrite:
        parser.error(
            f"Model already exists: {model_path}. "
            "Use --model-name with a different name, or add --overwrite to replace it."
        )

    # Configure the number of vehicles in the observation.
    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": args.obs_vehicles,
        }
    }

    env = gym.make(ENV_NAME, config=config)
    print(f"Observation shape: {env.observation_space.shape}")

    try:
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            learning_rate=3e-4,
            n_steps=1024,       # Collect 1,024 transitions before each PPO update.
            batch_size=64,      # Optimize on minibatches of 64 transitions.
            n_epochs=10,        # Reuse each rollout for 10 optimization passes.
            gamma=0.8,          # Same discount factor as the current DQN baseline.
            gae_lambda=0.95,    # Controls advantage estimation.
            clip_range=0.2,     # PPO's clipped policy objective.
            verbose=1,
            seed=42,
        )

        # The number of training steps comes from --timesteps (or its default).
        model.learn(total_timesteps=args.timesteps)

        # Create the models/ folder if it doesn't exist, then save the model.
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path))
        print(f"Training complete! Model saved to {model_path}")
    finally:
        # Close the environment even if training raises an exception.
        env.close()


# Run training only when this file is executed directly (python PPO.py).
# Importing PPO.py from another module will not automatically start training.
if __name__ == "__main__":
    main()
