<h1 align="center"><strong>Highway RL Project</strong></h1>

A reinforcement learning project exploring how AI agents learn to make driving decisions in a simulated highway environment.

**Project Overview**

This project uses HighwayEnv, a simulation environment for autonomous driving and reinforcement learning.

Our goal is to train and evaluate reinforcement learning agents, investigate different algorithms and strategies, and analyze their performance under various traffic conditions.

**Technologies**

Python — Main programming language

HighwayEnv — Highway driving simulation

Stable-Baselines3 — Reinforcement learning algorithms

PyTorch — Deep learning framework

Gymnasium — Reinforcement learning environment interface

**Getting Started**

**Install the required libraries:**

pip install highway-env stable-baselines3 matplotlib

**Run the environment:**

python explore.py

**Train a DQN agent:**

python DQN.py

**Test the DQN agent:**

python test_DQN.py

**Train a PPO baseline agent:**

python PPO.py

PPO uses the same default `highway-fast-v0` environment as DQN and saves its trained model to `models/ppo_baseline.zip`. PPO updates in batches of 1,024 environment steps, so training may run slightly beyond the requested 20,000 steps.

**Project Status**

Currently in development. 
