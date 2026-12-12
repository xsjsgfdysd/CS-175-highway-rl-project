# Highway Reinforcement Learning Project

This project compares **Deep Q-Network (DQN)** and **Proximal Policy Optimization (PPO)** for autonomous driving decisions in a simulated highway environment.

## Project Overview

We use [HighwayEnv](https://highway-env.farama.org/) (`highway-fast-v0`) and [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) to investigate how **algorithm choice**, **observation size**, and **traffic density during training** affect an agent's driving behavior.

### Experimental Configurations

- **Algorithms:** DQN and PPO.
- **Observation sizes:** `5 × 5` (ego car plus up to 4 other vehicles) and `10 × 5` (ego car plus up to 9 other vehicles). Each row contains presence, x-position, y-position, x-velocity, and y-velocity.
- **Training traffic:** Fixed density or a randomly selected density (`0.5`, `1.0`, or `1.5`) at the start of each episode.

### Evaluation Metrics

The evaluation pipeline reports **collision rate**, **average speed**, **average episode reward**, and **completion rate**. It also records diagnostics such as lane usage, selected actions, invalid actions, and front-vehicle gaps before the final action.

## Requirements

- Python 3
- HighwayEnv and Gymnasium
- Stable-Baselines3

## Training Examples

Run commands from the repository's root directory.

**PPO with a fixed training configuration (5 × 5):**

```bash
python PPO.py --timesteps 100000 --obs-vehicles 5 --model-name ppo_fixed_5x5_100k
```

**PPO with randomized traffic density (10 × 5):**

```bash
python PPO_random_density.py --timesteps 100000 --obs-vehicles 10 --model-name ppo_random_10x5_100k
```

**DQN with randomized traffic density (10 × 5):**

```bash
python DQN_random_density.py --timesteps 100000 --obs-vehicles 10 --model-name dqn_random_10x5_100k
```

The random-density scripts and the standard PPO script save their models in `models/`.

## Evaluation Example

Evaluate a trained PPO model with **10 × 5** observations under **heavy traffic**:

```bash
python evaluate.py --algorithm ppo --model-name ppo_random_10x5_100k --obs-vehicles 10 --vehicles-density 1.5 --episodes 100 --quiet
```

Add `--render` to watch the highway simulation. The evaluator saves results in `results/`:

- `*_episodes.csv` — One row of detailed metrics per evaluation episode.
- `*_summary.csv` — Aggregate performance statistics across episodes.

**Important:** Match `--obs-vehicles` to the observation size used to train each model.

## File Descriptions

The following files are currently in the repository root:

| File | Description |
| --- | --- |
| `README.md` | Project overview, usage instructions, and file descriptions. |
| `project.ipynb` | A jupyter notebook that runs examples of each 


The following files are currently in the ./src directory:

| File | Description |
| --- | --- |
| `DQN.py` | Trains a DQN model with a fixed traffic density. |
| `DQN_random_density.py` | Trains a DQN model using a randomized traffic density each episode. |
| `PPO.py` | Trains a PPO model with a fixed traffic density. |
| `PPO_random_density.py` | Trains a PPO model using a randomized traffic density each episode. |
| `random_density_wrapper.py` | Randomly selects traffic density during environment resets. |
| `evaluate.py` | Evaluates trained PPO or DQN models and exports CSV results. |
| `test_DQN.py` | Runs a pretrained DQN agent in the highway simulation. |
| `test_PPO.py` | Runs a pretrained PPO agent in the highway simulation. |
| `create_graphs.py` | Plots episode rewards from training Monitor logs. |
| `explore.py` | Demonstrates highway driving with random actions. |
| `explore_environment.py` | Prints environment observations, actions, configuration, and step results. |


The following files are within the ./models directory. Pretrained models were included for project.ipynb to run properly.

| File | Description |
| --- | --- |
| `dqn_baseline.zip` | dqn baseline model |
| `dqn_fixed_5_vehicle.zip` | DQN model trained with a fixed traffic density and 5 observed vehicles |
| `dqn_fixed_10_vehicle.zip` | DQN model trained with a fixed traffic density and 10 observed vehicles |
| `dqn_random_5_vehicle.zip` | DQN model trained with a varied traffic density and 5 observed vehicles |
| `dqn_random_10_vehicle.zip` | DQN model trained with a varied traffic density and 10 observed vehicles |
| `ppo_fixed_5_vehicle.zip` | PPO model trained with a fixed traffic density and 5 observed vehicles |
| `ppo_random_5_vehicle.zip` | PPO model trained with a varied traffic density and 5 observed vehicles |



## References

- [HighwayEnv Documentation](https://highway-env.farama.org/)
- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
