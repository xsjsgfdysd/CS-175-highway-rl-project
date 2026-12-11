import gymnasium as gym
import highway_env

# Create the driving environment
env = gym.make("highway-v0", render_mode="human")

# Start a new episode
obs, info = env.reset(seed=42)

print("Observation shape:", obs.shape)
print("Action space:", env.action_space)
print("Available actions:",
      env.unwrapped.action_type.actions_indexes)

# Take random actions
for step in range(10):
    action = env.action_space.sample()
    #action = 4

    obs, reward, terminated, truncated, info = env.step(action)

    print(f"Step {step}: Action={action}, Reward={reward:.3f}")

    if terminated or truncated:
        obs, info = env.reset()
print(obs)
print(env.observation_space)
print(env.unwrapped.config)

env.close()