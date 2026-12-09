"""Train 10x5 PPO with random episode densities and reduced perception.

Place beside random_density_wrapper.py. Example:
    python PPO_random_density_low_perception.py --timesteps 100000 --perception-distance 100
"""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import gymnasium as gym
import highway_env  # Register highway-fast-v0.
from stable_baselines3 import PPO
from random_density_wrapper import RandomDensityWrapper

ROOT = Path(__file__).resolve().parent
ENV_NAME = 'highway-fast-v0'
MODELS_DIR = ROOT / 'models'
LOGS_DIR = ROOT / 'logs'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timesteps', type=int, default=100_000)
    parser.add_argument('--perception-distance', type=float, default=120.0)
    parser.add_argument('--densities', type=float, nargs='+', default=[0.5, 1.0, 1.5])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model-name', default=None)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.timesteps <= 0 or args.seed < 0:
        parser.error('Timesteps must be positive and seed nonnegative.')
    if not math.isfinite(args.perception_distance) or args.perception_distance <= 0:
        parser.error('Perception distance must be positive and finite.')
    if any(not math.isfinite(d) or d <= 0 for d in args.densities):
        parser.error('Densities must be positive and finite.')
    if len(set(args.densities)) != len(args.densities):
        parser.error('Densities must not contain duplicates.')
    distance_tag = f'{args.perception_distance:g}'.replace('.', 'p')
    steps_tag = f'{args.timesteps // 1000}k' if args.timesteps % 1000 == 0 else str(args.timesteps)
    name = args.model_name or f'ppo_random_10x5_{steps_tag}_perception_{distance_tag}m'
    if name.endswith('.zip'):
        name = name[:-4]
    if not name or name in ('.', '..') or Path(name).name != name:
        parser.error('Model name must be a filename, not a folder path.')
    args.model_path = MODELS_DIR / f'{name}.zip'
    args.log_path = LOGS_DIR / f'{name}_density_schedule.csv'
    for path in (args.model_path, args.log_path):
        if path.exists() and not args.overwrite:
            parser.error(f'{path} already exists. Choose another name or use --overwrite.')
    return args


def set_perception_distance(env, distance):
    """Change the observation cutoff on this environment instance only."""
    original = float(env.unwrapped.PERCEPTION_DISTANCE)
    if not 0 < distance < original:
        raise ValueError(f'Use a distance between 0 and the default {original:g} m (exclusive).')
    env.unwrapped.PERCEPTION_DISTANCE = float(distance)
    return original


def main():
    args = parse_args()
    config = {'observation': {'type': 'Kinematics', 'vehicles_count': 10}}
    base_env = gym.make(ENV_NAME, config=config)
    try:
        # Set before the first training reset. The setting persists across resets.
        original = set_perception_distance(base_env, args.perception_distance)
        env = RandomDensityWrapper(base_env, densities=args.densities, seed=args.seed)
        if env.observation_space.shape != (10, 5):
            raise ValueError(f'Unexpected observation shape: {env.observation_space.shape}')
        print(f'Observation shape: {env.observation_space.shape}')
        print(f'Perception distance: {original:g} -> {env.unwrapped.PERCEPTION_DISTANCE:g} m')
        print(f'Random episode densities: {args.densities}')
        print(f'Training timesteps: {args.timesteps}')

        # Match the original PPO_random_density.py hyperparameters.
        model = PPO(
            'MlpPolicy', env,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            learning_rate=3e-4, n_steps=1024, batch_size=64, n_epochs=10,
            gamma=0.8, gae_lambda=0.95, clip_range=0.2,
            verbose=1, seed=args.seed,
        )
        model.learn(total_timesteps=args.timesteps)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(args.model_path))
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with args.log_path.open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['episode', 'vehicles_density', 'perception_distance_m'])
            for episode, density in enumerate(env.density_history, start=1):
                writer.writerow([episode, density, args.perception_distance])
        print(f'\nModel saved to: {args.model_path}')
        print(f'Density schedule saved to: {args.log_path}')
        counts = Counter(env.density_history)
        for density in sorted(args.densities):
            print(f'  Density {density:g}: {counts[density]} episodes')
    finally:
        base_env.close()


if __name__ == '__main__':
    main()
