import gymnasium as gym
import highway_env
from stable_baselines3 import DQN
from pathlib import Path

# Create environment without rendering
env = gym.make("highway-fast-v0")

# Create the DQN agent
model = DQN(
    "MlpPolicy",
    env,
    policy_kwargs=dict(net_arch=[256, 256]),
    learning_rate=5e-4,
    buffer_size=15000,
    learning_starts=200,
    batch_size=32,
    gamma=0.8,
    train_freq=1,
    gradient_steps=1,
    target_update_interval=50,
    verbose=1,
    seed=42,
)

# Train a baseline agent
model.learn(total_timesteps=20_000)

# Save the trained model
Path("models").mkdir(exist_ok=True)
model.save("models/dqn_baseline")

env.close()

print("Training complete!")
