# create a graph from csv saved during training process

import matplotlib.pyplot as plt
from stable_baselines3.common.monitor import load_results
from stable_baselines3.common import results_plotter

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
plt.title("DQN Training Rewards (10 Vehicles)")
plt.grid()
plt.savefig("logs/dqn_10vehicles_rewards.png")
plt.show()


log_dir = "./logs/"  # Directory containing monitor.csv (or *.monitor.csv)

# Plot episode rewards over timesteps
results_plotter.plot_results(
    [log_dir], 
    num_timesteps=1e5, 
    x_axis=results_plotter.X_TIMESTEPS,  # Options: X_TIMESTEPS, X_EPISODES, X_WALLTIME
    task_name="Training Reward"
)
plt.show()
