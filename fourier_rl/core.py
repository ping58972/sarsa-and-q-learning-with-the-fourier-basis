"""Fourier features and one-step semi-gradient control."""

from itertools import product

import numpy as np


class FourierBasis:
    """Map bounded observations to coupled cosine features."""

    def __init__(self, low: np.ndarray, high: np.ndarray, order: int):
        self.low = np.asarray(low, dtype=np.float64)
        self.scale = np.asarray(high, dtype=np.float64) - self.low
        self.coefficients = np.array(
            list(product(range(order + 1), repeat=self.low.size)), dtype=np.float64
        )
        self.frequencies = np.pi * self.coefficients
        self.step_divisors = np.linalg.norm(self.coefficients, axis=1)
        self.step_divisors[0] = 1.0  # The constant feature takes the base step size.

    def encode(self, observation: np.ndarray) -> np.ndarray:
        normalized = (observation - self.low) / self.scale
        return np.cos(self.frequencies @ normalized)


class LinearAgent:
    """Estimate Q(s, a) with a separate linear weight vector for each action."""

    def __init__(self, basis: FourierBasis, action_count: int, alpha: float):
        self.basis = basis
        self.weights = np.zeros((action_count, len(basis.coefficients)))
        self.step_sizes = alpha / basis.step_divisors

    @staticmethod
    def choose(values: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
        if epsilon > 0 and rng.random() < epsilon:
            return int(rng.integers(values.size))

        best_action = int(np.argmax(values))
        ties = np.flatnonzero(values == values[best_action])
        return best_action if ties.size == 1 else int(rng.choice(ties))

    def update(self, features: np.ndarray, action: int, target: float) -> None:
        prediction = self.weights[action] @ features
        self.weights[action] += (target - prediction) * self.step_sizes * features


def train_episode(env, agent, method, epsilon, gamma, rng, seed=None):
    """Collect one episode and update after each observed transition."""
    observation, _ = env.reset(seed=seed)
    features = agent.basis.encode(observation)
    action = agent.choose(agent.weights @ features, epsilon, rng)
    episode_return = 0.0

    while True:
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_return += reward
        target = reward

        if not terminated:
            next_features = agent.basis.encode(observation)
            next_values = agent.weights @ next_features
            if method == "sarsa":
                next_action = agent.choose(next_values, epsilon, rng)
                target += gamma * next_values[next_action]
            else:
                target += gamma * np.max(next_values)

        # A time-limit truncation stops data collection but keeps the bootstrap.
        agent.update(features, action, target)
        if terminated or truncated:
            return episode_return, bool(terminated)

        if method == "q-learning":
            next_action = agent.choose(agent.weights @ next_features, epsilon, rng)
        features, action = next_features, next_action


def evaluate_episode(env, agent, seed):
    """Measure a frozen greedy policy, or uniform random actions if agent is None."""
    observation, _ = env.reset(seed=seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    episode_return = 0.0

    while True:
        if agent is None:
            action = int(rng.integers(env.action_space.n))
        else:
            features = agent.basis.encode(observation)
            action = agent.choose(agent.weights @ features, epsilon=0.0, rng=rng)
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_return += reward
        if terminated or truncated:
            return episode_return, bool(terminated)
