import gymnasium as gym
import highway_env

env = gym.make("highway-v0")

obs, info = env.reset(seed=42)

print("Observation shape:", obs.shape)
print("Observation:", obs)
print("Action space:", env.action_space)

print("\nAvailable actions:")
print(env.unwrapped.action_type.actions_indexes)

print("\nEnvironment configuration:")
for key, value in env.unwrapped.config.items():
    print(key, ":", value)

print("\nOne simulation step:")
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)

print("Observation:", obs)
print("Reward:", reward)
print("Additional info:", info)
env.close()