import gymnasium as gym
import highway_env
from stable_baselines3 import DQN

model = DQN.load("models/dqn_baseline")

env = gym.make("highway-fast-v0", render_mode="human")

for episode in range(5):
    obs, info = env.reset(seed=100 + episode)

    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    print(
        f"Episode {episode + 1}: "
        f"Reward={total_reward:.2f}, "
        f"Crashed={info['crashed']}"
    )

env.close()