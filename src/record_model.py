
import argparse
from pathlib import Path

import gymnasium as gym
import highway_env
from stable_baselines3 import DQN

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
VIDEOS_DIR = ROOT / "videos"

ENV_NAME = "highway-fast-v0"


def main():
    parser = argparse.ArgumentParser(
        description="Record a trained DQN agent in HighwayEnv"
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Model filename, e.g. dqn_fixed_10"
    )

    parser.add_argument(
        "--obs-vehicles",
        type=int,
        default=5
    )

    parser.add_argument(
        "--density",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1
    )

    args = parser.parse_args()

    # Load trained model
    model_path = MODELS_DIR / args.model

    model = DQN.load(str(model_path))

    # IMPORTANT: Match the training environment configuration
    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": args.obs_vehicles,
            "features": ["presence", "x", "y", "vx", "vy"],
        },
        "vehicles_count": 50,
        "vehicles_density": args.density,
    }

    # Create environment with image rendering enabled
    env = gym.make(
        ENV_NAME,
        config=config,
        render_mode="rgb_array"
    )

    # Wrap environment with video recorder
    video_dir = VIDEOS_DIR / args.model
    video_dir.mkdir(parents=True, exist_ok=True)

    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(video_dir),
        name_prefix=args.model,
        episode_trigger=lambda episode: True
    )

    print(f"Loaded model: {model_path}")
    print(f"Observation vehicles: {args.obs_vehicles}")
    print(f"Traffic density: {args.density}")
    print(f"Saving videos to: {video_dir}")

    try:
        for episode in range(args.episodes):

            obs, info = env.reset(seed=100 + episode)

            terminated = False
            truncated = False
            total_reward = 0
            steps = 0

            while not (terminated or truncated):

                # Have the trained model select an action
                action, _ = model.predict(
                    obs,
                    deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward
                steps += 1

            print(
                f"Episode {episode + 1}: "
                f"Reward = {total_reward:.2f}, "
                f"Steps = {steps}"
            )

    finally:
        env.close()

    print("Recording complete!")


if __name__ == "__main__":
    main()
