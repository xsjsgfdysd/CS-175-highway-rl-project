# random_density_wrapper.py
import gymnasium as gym
import numpy as np


class RandomDensityWrapper(gym.Wrapper):
    """Select a new traffic density before each episode begins."""

    def __init__(self, env, densities=(0.5, 1.0, 1.5), seed=42):
        super().__init__(env)
        self.densities = tuple(float(d) for d in densities)
        #random number generator
        self.rng = np.random.default_rng(seed)
        self.density_history = []

    def reset(self, *, seed=None, options=None):
        # SB3 passes a seed on its first reset; later auto-resets use seed=None.
        # Re-seeding only when seed is provided makes a run reproducible while
        # still generating a new density on each subsequent episode.
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        #use the random number generator to choose a value among densities
        density = float(self.rng.choice(self.densities))

        # HighwayEnv supports options={"config": {...}} on reset.  Updating
        # this BEFORE the reset ensures newly spawned traffic uses the density.
        reset_options = dict(options) if options is not None else {}
        episode_config = dict(reset_options.get("config", {}))
        episode_config["vehicles_density"] = density
        reset_options["config"] = episode_config

        observation, info = self.env.reset(seed=seed, options=reset_options)
        self.density_history.append(density)
        return observation, info