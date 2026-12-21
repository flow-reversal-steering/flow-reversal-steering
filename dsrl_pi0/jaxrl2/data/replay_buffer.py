"""Numpy replay buffer with the insert / sample / iterator API used by DSRL trainers."""

from __future__ import annotations

from typing import Any

import numpy as np

from jaxrl2.data.dataset import DatasetDict


def _zeros_like_space(space, capacity: int) -> np.ndarray:
    return np.zeros((capacity, *space.shape), dtype=space.dtype)


class ReplayBuffer:
    def __init__(self, observation_space, action_space, capacity: int):
        self.capacity = int(capacity)
        self._size = 0
        self._insert_index = 0
        self._traj_counter = 0
        self._rng = np.random.default_rng()

        self._obs = {
            key: _zeros_like_space(space, self.capacity)
            for key, space in observation_space.spaces.items()
        }
        self._next_obs = {
            key: np.zeros_like(value) for key, value in self._obs.items()
        }
        self._actions = _zeros_like_space(action_space, self.capacity)
        self._next_actions = np.zeros_like(self._actions)
        self._rewards = np.zeros((self.capacity,), dtype=np.float32)
        self._masks = np.zeros((self.capacity,), dtype=np.float32)
        self._discount = np.zeros((self.capacity,), dtype=np.float32)

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return self._size

    def increment_traj_counter(self) -> None:
        self._traj_counter += 1

    def insert(self, data: dict[str, Any]) -> None:
        idx = self._insert_index
        for key, value in data["observations"].items():
            self._obs[key][idx] = np.asarray(value)
        for key, value in data["next_observations"].items():
            self._next_obs[key][idx] = np.asarray(value)
        self._actions[idx] = np.asarray(data["actions"])
        self._next_actions[idx] = np.asarray(data.get("next_actions", data["actions"]))
        self._rewards[idx] = np.asarray(data["rewards"], dtype=np.float32)
        self._masks[idx] = np.asarray(data["masks"], dtype=np.float32)
        self._discount[idx] = np.asarray(data.get("discount", 1.0), dtype=np.float32)
        self._insert_index = (self._insert_index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> DatasetDict:
        if self._size < 1:
            raise ValueError("Cannot sample from an empty replay buffer")
        indices = self._rng.integers(0, self._size, size=int(batch_size))
        batch = {
            "observations": {key: value[indices] for key, value in self._obs.items()},
            "next_observations": {key: value[indices] for key, value in self._next_obs.items()},
            "actions": self._actions[indices],
            "next_actions": self._next_actions[indices],
            "rewards": self._rewards[indices],
            "masks": self._masks[indices],
            "discount": self._discount[indices],
        }
        return DatasetDict(batch)

    def get_iterator(self, batch_size: int):
        while True:
            yield self.sample(batch_size)
