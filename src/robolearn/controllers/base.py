"""The common interface every policy in this project must follow."""

from abc import ABC, abstractmethod

import numpy as np

# An observation from FetchReach is a dict of three numpy arrays.
Observation = dict[str, np.ndarray]


class Policy(ABC):
    """Anything that turns an observation into an action."""

    name: str = "policy"

    @abstractmethod
    def predict(self, obs: Observation) -> np.ndarray:
        """Return an action: a float32 array of shape (4,), values in [-1, 1]."""

    def reset(self) -> None:  # noqa: B027  (optional hook: default is a no-op)
        """Called at the start of every episode. Most policies need nothing here."""
