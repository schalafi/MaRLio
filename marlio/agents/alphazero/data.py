"""Training data for the network: what the search chose, and what happened next.

Step 3 of the plan gives the network a **head start** by copying plain MCTS.
Plain MCTS plays a stretch of a level; at every real move we keep one
**sample**:

* ``x``: what the network would see at that moment (``features.encode``),
* ``policy``: how the search's 50 simulations split over the 6 combos
  (``SearchResult.visit_policy``). Copying this teaches the network which
  moves the search likes,
* ``value``: the progress that really followed, the network's value target.

The value target is computed after the stretch is over, from the moves that
were really played (``value_targets``): for move ``t``,

    value_t = r_t + 0.99 r_{t+1} + 0.99^2 r_{t+2} + ...   (100 moves at most)

where ``r`` is the pixels Mario gained in that move, minus 400 on the move he
dies, minus 200 on a move he gets hurt, plus 2,000 on the move he reaches the
flag (the same terms plain MCTS scores with). The game is deterministic, so
this is not a noisy estimate: it is exactly what those moves lead to.

A moment near the end of a stretch that stopped early (because we only play
so many moves) doesn't have its 100 moves of future, so its value would be
too low. Those samples are left out (``complete``), unless the stretch ended
because Mario died or reached the flag: then the future is known.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from marlio.agents.alphazero.network import DISCOUNT, VALUE_HORIZON

DEATH_PENALTY = 400
DAMAGE_PENALTY = 200
FLAG_BONUS = 2000


def value_targets(rewards: np.ndarray, discount: float = DISCOUNT, horizon: int = VALUE_HORIZON) -> np.ndarray:
    """The discounted sum of the next ``horizon`` rewards, for every move."""
    rewards = np.asarray(rewards, np.float64)
    out = np.zeros(len(rewards))
    weights = discount ** np.arange(horizon)
    for t in range(len(rewards)):
        window = rewards[t:t + horizon]
        out[t] = float(window @ weights[:len(window)])
    return out.astype(np.float32)


@dataclass
class Stretch:
    """One stretch of play by the search, move by move."""

    level: str
    start_move: int               # where in the saved run it started (0 = level start)
    delay: int                    # frames of standing still before the first search
    inputs: list[np.ndarray] = field(default_factory=list)
    policies: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    xs: list[int] = field(default_factory=list)
    ended: str = "moves"          # moves (ran out of moves), died, or cleared

    def add(self, x: np.ndarray, policy: np.ndarray, reward: float, mario_x: int) -> None:
        self.inputs.append(x)
        self.policies.append(policy)
        self.rewards.append(reward)
        self.xs.append(mario_x)

    def complete(self, horizon: int = VALUE_HORIZON) -> np.ndarray:
        """Which samples have a known future (see the module docstring)."""
        n = len(self.rewards)
        if self.ended != "moves":
            return np.ones(n, bool)
        return np.arange(n) + horizon <= n

    def arrays(self) -> dict[str, np.ndarray]:
        keep = self.complete()
        return {
            "x": np.array(self.inputs, np.float32)[keep],
            "policy": np.array(self.policies, np.float32)[keep],
            "value": value_targets(np.array(self.rewards))[keep],
            "mario_x": np.array(self.xs, np.int32)[keep],
        }

    def save(self, path: str | Path) -> int:
        """Save the complete samples as .npz; returns how many."""
        arrays = self.arrays()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays, level=self.level, start_move=self.start_move,
                            delay=self.delay, ended=self.ended)
        return len(arrays["x"])


def load_samples(paths: list[Path]) -> dict[str, np.ndarray]:
    """All samples from these .npz files, plus ``group``: which file each came from."""
    parts: dict[str, list[np.ndarray]] = {"x": [], "policy": [], "value": [], "mario_x": [], "group": []}
    for i, path in enumerate(paths):
        with np.load(path) as data:
            n = len(data["x"])
            if n == 0:
                continue
            for key in ("x", "policy", "value", "mario_x"):
                parts[key].append(data[key])
            parts["group"].append(np.full(n, i, np.int32))
    return {key: np.concatenate(value) for key, value in parts.items()}
