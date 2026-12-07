"""Evaluate saved DQN or PPO agents on HighwayEnv and export CSV results.

Examples (run from the folder containing this file):
    python evaluate.py
    python evaluate.py --algorithm dqn
    python evaluate.py --algorithm ppo --episodes 100 --first-seed 1000
    python evaluate.py --algorithm ppo --model-name ppo_baseline --render --episodes 5
    python evaluate.py --algorithm ppo --model-name ppo_10x5_50k --obs-vehicles 10 --episodes 100 --first-seed 1000
    python evaluate.py --algorithm ppo --model-name ppo_50k --vehicles-density 0.5 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_50k --vehicles-density 1.0 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_50k --vehicles-density 1.5 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_10x5_50k --vehicles-density 0.5 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_10x5_50k --vehicles-density 1.0 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_10x5_50k --vehicles-density 1.5 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_10x5_100k --vehicles-density 0.5 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_10x5_100k --vehicles-density 1.0 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_10x5_100k --vehicles-density 1.5 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_5x5_100k --vehicles-density 0.5 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_5x5_100k --vehicles-density 1.0 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_5x5_100k --vehicles-density 1.5 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_10x5_100k --vehicles-density 0.5 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_10x5_100k --vehicles-density 1.0 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --model-name ppo_random_10x5_100k --vehicles-density 1.5 --obs-vehicles 10 --quiet
    python evaluate.py --algorithm ppo --episodes 100

Future experiments can vary the observation size or traffic without editing code:
    python evaluate.py --algorithm ppo --model-name ppo_large_obs --obs-vehicles 10
    python evaluate.py --algorithm ppo --vehicles-count 35 --run-name ppo_heavy

IMPORTANT: An observation-size override must match how the model was TRAINED.
"""

import argparse
import csv
from collections import deque
from pathlib import Path
from statistics import fmean, stdev

import gymnasium as gym
import highway_env  # Registers "highway-fast-v0" with Gymnasium
from stable_baselines3 import DQN, PPO


ROOT = Path(__file__).resolve().parent  # Directory containing evaluate.py
ENV_NAME = "highway-fast-v0"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def filename_only(parser, name, label):
    """Reject folder paths so all model/result files stay in their intended folders."""
    if not name or name in (".", "..") or Path(name).name != name:
        parser.error(f"{label} must be a filename, not a folder path")
    return name


def parse_arguments():
    """Read optional settings supplied after `python evaluate.py` in the terminal."""
    parser = argparse.ArgumentParser(description="Evaluate a saved DQN or PPO highway agent")

    # Examples: --algorithm ppo  OR  --algorithm dqn. PPO is the default.
    parser.add_argument("--algorithm", choices=["ppo", "dqn"], default="ppo",
                        help="Algorithm used to train the saved model (default: ppo)")
    # Optional filename WITHOUT a folder path. Defaults to ppo_baseline or dqn_baseline.
    # Either "ppo_baseline" or "ppo_baseline.zip" is accepted.
    parser.add_argument("--model-name", default="ppo_baseline.zip",
                        help="Model in models/ (default: ppo_baseline.zip)")
    # Example: --episodes 5 for a quick run; omitted means 100 episodes.
    parser.add_argument("--episodes", type=int, default=100,
                        help="Number of evaluation episodes (default: 100)")
    # Seeds will be 1000, 1001, ..., 1099 by default. Use the SAME seeds for DQN/PPO.
    parser.add_argument("--first-seed", type=int, default=1000,
                        help="Seed for the first evaluation episode (default: 1000)")
    # Include --render by itself to open the driving simulation (slower).
    parser.add_argument("--render", action="store_true",
                        help="Show the driving simulation while evaluating")
    # Include --quiet by itself to suppress the episode-by-episode printout.
    parser.add_argument("--quiet", action="store_true",
                        help="Only print the final evaluation summary")

    # Future experiments: only specify these if you want to OVERRIDE the defaults.
    # `--obs-vehicles 10` creates 10x5 observations; the model must expect 10x5.
    parser.add_argument("--obs-vehicles", type=int, default=5,
                        help="Vehicles in the Kinematics observation (default: 5)")
    # These affect the test traffic. Set identically for fair DQN/PPO comparisons.
    parser.add_argument("--vehicles-count", type=int, default=20,
                        help="Number of other vehicles in the simulation (default: 20)")
    parser.add_argument("--vehicles-density", type=float, default=1.0,
                        help="HighwayEnv traffic density setting (default: 1.0)")

    # `--run-name ppo_heavy` saves results/ppo_heavy_episodes.csv and _summary.csv.
    # By default, result filenames are based on the model name.
    parser.add_argument("--run-name", default=None,
                        help="Prefix for the CSV filenames (default: model name)")
    # Include --overwrite by itself to REPLACE existing result CSVs.
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow overwriting previous evaluation CSV files")

    args = parser.parse_args()  # Read the command arguments; no interactive prompts.

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.first_seed < 0:
        parser.error("--first-seed cannot be negative")
    if args.obs_vehicles is not None and args.obs_vehicles < 1:
        parser.error("--obs-vehicles must be at least 1")
    if args.vehicles_count is not None and args.vehicles_count < 0:
        parser.error("--vehicles-count cannot be negative")
    if args.vehicles_density is not None and args.vehicles_density <= 0:
        parser.error("--vehicles-density must be positive")

    args.model_name = args.model_name or f"{args.algorithm}_baseline"
    filename_only(parser, args.model_name, "--model-name")
    model_stem = (args.model_name[:-4] if args.model_name.endswith(".zip")
                  else args.model_name)
    if not model_stem:
        parser.error("--model-name cannot be just '.zip'")

    args.model_path = MODELS_DIR / f"{model_stem}.zip"
    # Automatically include traffic density in the result filename.
    if args.run_name is None:
        if args.vehicles_density is not None:
            density_tag = str(args.vehicles_density).replace(".", "p")
            args.run_name = f"{model_stem}_density_{density_tag}"
        else:
            args.run_name = model_stem
    filename_only(parser, args.run_name, "--run-name")
    args.episode_csv = RESULTS_DIR / f"{args.run_name}_episodes.csv"
    args.summary_csv = RESULTS_DIR / f"{args.run_name}_summary.csv"

    if not args.model_path.is_file():
        parser.error(f"Model not found: {args.model_path}. Train it first.")
    # Check BEFORE evaluating so we don't waste 100 episodes before discovering a clash.
    existing = [p for p in (args.episode_csv, args.summary_csv) if p.exists()]
    if existing and not args.overwrite:
        parser.error(
            f"Result CSV already exists: {existing[0]}. "
            "Use --run-name with a new name, or add --overwrite to replace it."
        )
    return args


def create_environment(args):
    """Use baseline HighwayEnv settings unless explicitly overridden."""
    config = {}
    if args.obs_vehicles is not None:
        config["observation"] = {"type": "Kinematics", "vehicles_count": args.obs_vehicles}
    if args.vehicles_count is not None:
        config["vehicles_count"] = args.vehicles_count
    if args.vehicles_density is not None:
        config["vehicles_density"] = args.vehicles_density

    return gym.make(
        ENV_NAME,
        config=config or None,
        render_mode="human" if args.render else None,
    )


def front_gap_m(env):
    """Return the longitudinal center-to-center distance
    to the nearest vehicle ahead in the ego car's current lane.

    Returns None if no front vehicle is detected.
    Call this BEFORE env.step(action).
    """

    # Access the RL-controlled vehicle from HighwayEnv.
    ego = env.unwrapped.vehicle

    # Find the nearest vehicles ahead and behind in the current lane.
    # We only need the front vehicle, so ignore the rear vehicle.
    front, _ = env.unwrapped.road.neighbour_vehicles(ego)

    # If there is no vehicle ahead, distance is unavailable.
    if front is None:
        return None

    # Retrieve the geometry of the ego vehicle's current lane.
    lane = env.unwrapped.road.network.get_lane(ego.lane_index)

    # Convert world positions into positions along the lane.
    # [0] selects the longitudinal coordinate.
    front_position = lane.local_coordinates(front.position)[0]
    ego_position = lane.local_coordinates(ego.position)[0]

    # Return the longitudinal distance between vehicle centers, in meters.
    return float(front_position - ego_position)


def evaluate(model, env, episodes, first_seed, quiet=False):
    """Collect one metrics row per episode, including crash diagnostics."""
    rows = []
    # Map discrete action IDs to names such as SLOWER and LANE_LEFT.
    action_names = env.unwrapped.action_type.actions
    rightmost_lane = int(env.unwrapped.config["lanes_count"]) - 1

    for episode in range(episodes):
        seed = first_seed + episode
        obs, info = env.reset(seed=seed)  # Each test episode gets its own fixed seed.
        total_reward = 0.0
        speeds = []
        steps = 0
        right_lane_steps = 0
        slower_actions = 0
        lane_change_actions = 0

        # Count actions that are unavailable in the current state.
        invalid_action_count = 0
        invalid_slower_count = 0

        last_actions = deque(maxlen=3)
        last_front_gap = None
        terminated = truncated = False

        while not (terminated or truncated):
            # Record what was ahead BEFORE choosing the next action.
            last_front_gap = front_gap_m(env)
            # Deterministic action: test the learned policy, without exploration or training.
            action, _ = model.predict(obs, deterministic=True)
            action_id = int(action)
            action_name = action_names.get(action_id, str(action_id))

            last_actions.append(action_name)
            slower_actions += int(action_name == "SLOWER")
            lane_change_actions += int(action_name in ("LANE_LEFT", "LANE_RIGHT"))

            # Check whether the selected action is currently available.
            # Must happen BEFORE env.step().
            available_actions = env.unwrapped.action_type.get_available_actions()

            invalid = action_id not in available_actions
            invalid_action_count += int(invalid)

            # Specifically count unavailable SLOWER actions.
            if invalid and action_name == "SLOWER":
                invalid_slower_count += 1

            obs, reward, terminated, truncated, info = env.step(action_id)
            total_reward += float(reward)
            speeds.append(float(info["speed"]))
            steps += 1
            # In highway-fast-v0, lane 0 is the leftmost and lane 2 is the rightmost.
            lane_id = int(env.unwrapped.vehicle.lane_index[2])
            right_lane_steps += int(lane_id == rightmost_lane)

        crashed = bool(info["crashed"])  # A missing key should raise an error.
        completed = bool(truncated and not crashed)
        collision_lane = lane_id if crashed else ""
        crash_in_right_lane = int(lane_id == rightmost_lane) if crashed else ""

        row = {
            "algorithm": type(model).__name__.lower(),
            "episode": episode + 1,
            "seed": seed,
            # Record the environment configuration for each episode.
            "vehicles_density": env.unwrapped.config["vehicles_density"],
            "vehicles_count": env.unwrapped.config["vehicles_count"],
            "observation_shape": str(env.observation_space.shape),
            "reward": total_reward,
            "avg_speed_m_s": fmean(speeds),  # Mean step speed within this episode.
            "collision": int(crashed),
            "completed": int(completed),
            "time_limit_reached": int(truncated),
            "steps": steps,
            # Lane statistics help test whether crashes cluster in the rightmost lane.
            "right_lane_steps": right_lane_steps,
            "right_lane_fraction": right_lane_steps / steps,
            "collision_lane_id": collision_lane,  # Blank for non-crash episodes.
            "crash_in_right_lane": crash_in_right_lane,
            # Action / front-gap diagnostics are recorded without modifying the environment.
            "last_action": last_actions[-1],
            "last_3_actions": "|".join(last_actions),
            "front_gap_before_last_action_m": last_front_gap if last_front_gap is not None else "",
            "slower_action_count": slower_actions,
            "lane_change_action_count": lane_change_actions,

            # Invalid action diagnostics
            "invalid_action_count": invalid_action_count,
            "invalid_slower_count": invalid_slower_count,
        }
        rows.append(row)
        if not quiet:
            print(
                f"Episode {episode + 1:3d} (seed={seed}): "
                f"reward={total_reward:6.2f}, "
                f"speed={row['avg_speed_m_s']:5.2f} m/s, "
                f"crashed={crashed}, completed={completed}, "
                f"collision_lane={collision_lane if crashed else '-'}"
            )

    return rows


def save_csv(path, rows):
    """Save dictionaries as columns in a CSV (one row per episode or summary)."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(args, env, rows):
    """Compute summary metrics; speed and reward are averages across episodes."""
    crashes = sum(row["collision"] for row in rows)
    completions = sum(row["completed"] for row in rows)
    total_steps = sum(row["steps"] for row in rows)
    right_lane_steps = sum(row["right_lane_steps"] for row in rows)
    right_lane_crashes = sum(row["crash_in_right_lane"] == 1 for row in rows)
    return {
        "algorithm": args.algorithm,
        "model": args.model_path.name,
        "environment": ENV_NAME,
        "episodes": len(rows),
        "first_seed": args.first_seed,
        "last_seed": args.first_seed + len(rows) - 1,
        "observation_shape": str(env.observation_space.shape),
        "vehicles_count": env.unwrapped.config["vehicles_count"],
        "vehicles_density": env.unwrapped.config["vehicles_density"],
        # Episode reward statistics.
        "mean_reward": fmean(row["reward"] for row in rows),
        "std_reward": (
            stdev(row["reward"] for row in rows)
            if len(rows) > 1 else float("nan")
        ),

        # Average speed statistics across episodes.
        "mean_speed_m_s": fmean(row["avg_speed_m_s"] for row in rows),
        "std_speed_m_s": (
            stdev(row["avg_speed_m_s"] for row in rows)
            if len(rows) > 1 else float("nan")
        ),

        # Episode duration statistics.
        "mean_episode_steps": fmean(row["steps"] for row in rows),
        "std_episode_steps": (
            stdev(row["steps"] for row in rows)
            if len(rows) > 1 else float("nan")
        ),
        "collision_count": crashes,
        "collision_rate": crashes / len(rows),
        "completion_count": completions,
        "completion_rate": completions / len(rows),
        # Compare crash lanes with the amount of time spent in the right lane.
        "right_lane_step_fraction": right_lane_steps / total_steps,
        "right_lane_collision_count": right_lane_crashes,
        "other_lane_collision_count": crashes - right_lane_crashes,
        "slower_action_fraction": sum(r["slower_action_count"] for r in rows) / total_steps,
        "lane_change_action_fraction": sum(r["lane_change_action_count"] for r in rows) / total_steps,
        "invalid_action_fraction": (
            sum(r["invalid_action_count"] for r in rows) / total_steps
        ),

        "invalid_slower_fraction": (
            sum(r["invalid_slower_count"] for r in rows) / total_steps
        ),

        "invalid_slower_among_slower": (
            sum(r["invalid_slower_count"] for r in rows)
            / max(1, sum(r["slower_action_count"] for r in rows))
        ),
    }


def main():
    args = parse_arguments()
    model_class = PPO if args.algorithm == "ppo" else DQN
    model = model_class.load(str(args.model_path))  # Evaluation only; no .learn().
    env = create_environment(args)

    try:
        # This prevents accidentally evaluating a 10x5 model using a 5x5 environment.
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Observation mismatch: model expects {model.observation_space.shape}, "
                f"environment provides {env.observation_space.shape}. "
                "Check --obs-vehicles and the model's training configuration."
            )
        if model.action_space != env.action_space:
            raise ValueError("Action-space mismatch between model and evaluation environment")

        print(f"Evaluating {args.model_path.name} on {ENV_NAME}...")
        print(f"Observation shape: {env.observation_space.shape}")
        print(f"Vehicles count:    {env.unwrapped.config['vehicles_count']}")
        print(f"Traffic density:   {env.unwrapped.config['vehicles_density']}")
        rows = evaluate(model, env, args.episodes, args.first_seed, args.quiet)
        # Record the specific model used in each episode.
        for row in rows:
            row["model"] = args.model_path.name
        summary = summarize(args, env, rows)
    finally:
        env.close()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_csv(args.episode_csv, rows)
    save_csv(args.summary_csv, [summary])

    print("\n--- Evaluation summary ---")
    print(f"Algorithm:         {summary['algorithm'].upper()}")
    print(f"Model:             {summary['model']}")
    print(f"Traffic density:   {summary['vehicles_density']}")
    print(f"Vehicles count:    {summary['vehicles_count']}")
    print(f"Observation shape: {summary['observation_shape']}")
    print(f"Episodes:          {summary['episodes']}")
    print(f"Mean reward:       {summary['mean_reward']:.2f}")
    print(f"Std reward:        {summary['std_reward']:.2f}")

    print(f"Mean speed:        {summary['mean_speed_m_s']:.2f} m/s")
    print(f"Std speed:         {summary['std_speed_m_s']:.2f} m/s")

    print(f"Mean episode steps: {summary['mean_episode_steps']:.2f}")
    print(f"Std episode steps:  {summary['std_episode_steps']:.2f}")
    print(f"Collision rate:    {summary['collision_rate']:.1%} ({summary['collision_count']} crashes)")
    print(f"Completion rate:   {summary['completion_rate']:.1%}")
    print(f"Right lane crashes: {summary['right_lane_collision_count']} / {summary['collision_count']}")
    print(f"Right lane usage:  {summary['right_lane_step_fraction']:.1%} of steps")
    # Invalid action diagnostics
    print(f"Invalid actions:   {summary['invalid_action_fraction']:.1%}")
    print(f"Invalid SLOWER:    {summary['invalid_slower_fraction']:.1%} of all steps")
    print(f"Invalid SLOWER:    {summary['invalid_slower_among_slower']:.1%} of SLOWER actions")

    print(f"Results saved to:  {args.episode_csv} and {args.summary_csv}")


if __name__ == "__main__":
    main()
