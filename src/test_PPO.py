#Seems like when the car starts from the right lane, it never turns to the left lane 
#even a car is in front of it. 
import argparse
from pathlib import Path

import gymnasium as gym
import highway_env  # Registers "highway-fast-v0" with Gymnasium.
from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parent
ENV_NAME = "highway-fast-v0"  # Must match the environment used for training.
MODELS_DIR = ROOT / "models"


def main():
    # These are OPTIONAL terminal arguments, not questions asked at runtime.
    # For example: python test_PPO.py --model-name ppo_baseline --episodes 5
    # Use --help to display all the available options.
    parser = argparse.ArgumentParser(description="Watch a trained PPO agent drive")

    # Name of the model saved by PPO.py in the models/ folder.
    # You may omit .zip: ppo_baseline and ppo_baseline.zip both work.
    parser.add_argument(
        "--model-name", default="ppo_baseline",
        help="Model to load from models/ (default: ppo_baseline)",
    )

    # Number of full episodes to watch (one episode ends at a crash or time limit).
    parser.add_argument(
        "--episodes", type=int, default=5,
        help="Number of test episodes to run (default: 5)",
    )

    # Set the INITIAL test seed. Each episode uses a different seed:
    # 1000, 1001, 1002, ... . These are separate from the PPO training seed.
    # Later, we will use the same evaluation seeds for DQN and PPO.
    # Example: python test_PPO.py --model-name ppo_smoke --episodes 3 --first-seed 1000
    parser.add_argument(
        "--first-seed", type=int, default=1000,
        help="Seed for the first test episode (default: 1000)",
    )

    # This is a FLAG: include --no-render by itself, with no True/False after it.
    # Normally a window opens; with --no-render, the test runs without graphics.
    # Example: python test_PPO.py --no-render  # Run without opening a driving window.
    parser.add_argument(
        "--no-render", action="store_true",
        help="Run episodes without opening the driving visualization",
    )

    # Parse the options supplied in the terminal into the args object.
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    # Only accept the filename because models/ is already selected above.
    if (Path(args.model_name).name != args.model_name
            or args.model_name in ("", ".", "..")):
        parser.error("--model-name must be a filename, not a folder path")

    # The training script saves models as .zip files.
    filename = (args.model_name if args.model_name.endswith(".zip")
                else f"{args.model_name}.zip")
    model_path = MODELS_DIR / filename
    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}. Train it with PPO.py first.")

    #Load the trained model. 
    # Loading the model restores the learned actor/critic parameters.
    # We here set the device to be CPU.
    model = PPO.load(str(model_path), device="cpu")

    # "human" shows the cars in a live window; None disables visual output.
    # Use the same default HighwayEnv configuration as the training baseline.
    render_mode = None if args.no_render else "human"
    env = gym.make(ENV_NAME, render_mode=render_mode)

    rewards = []
    speeds = []
    crashes = 0

    try:
        for episode in range(args.episodes):
            # Reset the environment with a reproducible, episode-specific seed.
            seed = args.first_seed + episode
            obs, info = env.reset(seed=seed)
            if not args.no_render:
                env.render()  # Show the initial road before the first action.

            total_reward = 0.0
            total_speed = 0.0
            steps = 0
            terminated = False
            truncated = False

            # Drive until the episode ends (e.g., a crash or the time limit).
            while not (terminated or truncated):
                # deterministic=True selects the most likely learned action.
                # It is intentional for consistently testing the policy's behavior.
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)

                # In render_mode="human", HighwayEnv draws each step automatically.
                total_reward += float(reward)
                total_speed += float(info["speed"])  # Vehicle speed in m/s.
                steps += 1

            crashed = bool(info["crashed"])
            crashes += int(crashed)
            avg_speed = total_speed / steps if steps else 0.0
            rewards.append(total_reward)
            speeds.append(avg_speed)

            # Truncation without a crash usually means the time limit was reached.
            print(
                f"Episode {episode + 1} (seed={seed}): "
                f"reward={total_reward:.2f}, steps={steps}, "
                f"avg_speed={avg_speed:.2f} m/s, "
                f"crashed={crashed}, time_limit_reached={truncated}"
            )

    finally:
        # Always close the simulation window, even if testing is interrupted.
        env.close()

    # Summary is for a quick sanity check, not a full scientific evaluation.
    print("\nPPO test summary:")
    print(f"  Model: {model_path.name}")
    print(f"  Episodes: {len(rewards)}")
    print(f"  Mean episode reward: {sum(rewards) / len(rewards):.2f}")
    print(f"  Mean episode speed: {sum(speeds) / len(speeds):.2f} m/s")
    print(f"  Collision rate: {crashes / len(rewards):.1%}")


if __name__ == "__main__":
    main()
