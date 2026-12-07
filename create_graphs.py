# create a graph from csv saved during training process

import matplotlib.pyplot as plt
from stable_baselines3.common.monitor import load_results

# Load training data
results = load_results("logs")

# Plot episode rewards
plt.figure(figsize=(10, 5))
plt.plot(
    results["t"],
    results["r"].rolling(50).mean()
)

plt.xlabel("Training Timesteps")
plt.ylabel("Episode Reward")
plt.title("DQN Training Rewards (5 Vehicles)")
plt.grid()
plt.savefig("logs/dqn_5vehicles_rewards.png")
plt.show()