import argparse
from pathlib import Path
import gymnasium as gym
import highway_env
from stable_baselines3 import DQN

# Used to save statistics to CSV
from stable_baselines3 import common

#model = DQN.load("models/dqn_baseline")


def parse_arguments():
    parser = argparse.ArgumentParser(
            description="Train a HighwayEnv PPO agent"
        )

    parser.add_argument(
            "--timesteps",
            type=int,
            default=20_000,
            help="Number of training steps (default: 20000)",
        )

    parser.add_argument(
        "--model-name",
        default="dqn_baseline",
        help="Saved model filename (default: dqn_baseline.zip)",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        default="store_false",
        help="Allow replacing an existing saved model",
    )

    # Number of vehicles included in the Kinematics observation.
    parser.add_argument(
        "--obs-vehicles",
        type=int,
        default=5,
        help="Number of vehicles in the observation (default: 5)",
    )

    parser.add_argument(
        "--density",
        type=float,
        default=1.0,
        help="Vehicle traffic density (default: 1.0)"
    )

    args = parser.parse_args()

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


    return args
    


def main():
    args = parse_arguments()

    # Make sure the filename ends with .zip exactly once:
    #   ppo_smoke     -> ppo_smoke.zip
    #   ppo_smoke.zip -> ppo_smoke.zip
    filename = args.model_name if args.model_name.endswith(".zip") else f"{args.model_name}.zip"

    config = {
            "observation": {
                "type": "Kinematics",
                "vehicles_count": args.obs_vehicles,
            },
            "vehicles_count":50,
            "vehicles_density":args.density
        }
    # default vehicle density = 1.0
    env = gym.make("highway-fast-v0", config=config)
    # to monitor the model stats throughout training process
    env = common.monitor.Monitor(env, filename="logs/dqn_5vehicles")

    print(env.observation_space)
    print(env.action_space)

    # Pulled stats from Park et al. (2025)
    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=[256, 256]),
        learning_rate=5e-4,
        buffer_size=100000,
        learning_starts=200,
        batch_size=32,
        gamma=0.8,
        train_freq=1,
        gradient_steps=1,
        target_update_interval=1000,
        verbose=1,
        seed=42,
        tensorboard_log="./logs/tensorboard/"
    )

    model.learn(args.timesteps, progress_bar=True)
    model.save("DQN_fixed_density_" + str(args.obs_vehicles) + "_vehicle_model")
    env.close()


if __name__ == "__main__":
    main()