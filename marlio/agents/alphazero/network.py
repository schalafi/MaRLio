"""The network: one small brain with two answers, a *policy* and a *value*.

Given what Mario sees now (``features.encode``: 688 numbers), it answers:

* **policy**: for each of the 6 combos of the search's menu (run right,
  run right + jump, jump, nothing, run left, run left + jump), how likely
  it is the move a good search would pick. MCTS tries likely moves first.
* **value**: how much progress Mario will still make from here, in pixels:
  the pixels he'll gain over the next ~100 moves (~7 s), minus 400 if he
  dies in that time, plus the flag bonus if he gets there, each move's
  pixels counting a little less the further away it is (``DISCOUNT``).
  MCTS uses it instead of a random rollout to judge a new moment.

The value is *progress still to come*, not "Mario's x": the network can't
know where in the level it is (the grid only shows the blocks around
Mario), but it can tell "a pit ahead" from "open ground ahead". And
because later pixels count less, reaching the flag sooner is worth more,
so moves that reach the flag don't tie (the problem plain MCTS had to fix
with its "earlier flag" bonus).

Shape: a multi-layer perceptron (MLP)

    688 inputs -> 256 -> 128 -> policy (6)
                             \\-> value (1)

with ReLU between layers, about 210,000 weights. It is small on purpose: a
guess takes ~0.1 ms in numpy on one core, next to ~2.5 ms for the
emulator to load a savestate and play 4 frames, so the network adds almost
nothing to the cost of a simulation and no GPU is needed.

A new network is **untrained**: its two heads start at zero, so the policy
is the same for every combo (1/6 each) and the value is 0 everywhere.
MCTS with an untrained network is a fair starting point: it knows nothing,
and it is not *misled* by random weights either. Training (a later step)
fills the weights in; this module only runs the network and saves it.

Saved as JSON (like the NEAT genomes): the shape and settings readable,
the weights as base64 float32.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from marlio.agents.alphazero import features
from marlio.agents.search.actions import ACTIONS

FORMAT = "marlio-alphazero-net"
HIDDEN = (256, 128)
# What the value means (used by training, written into every saved network).
DISCOUNT = 0.99           # a pixel one move later counts 0.99 as much
VALUE_HORIZON = 100       # moves the value looks ahead (~6.7 s at 4 frames a move)
VALUE_SCALE = 100.0       # the value head outputs pixels / 100, so its numbers stay near -1..10


def _encode(array: np.ndarray) -> dict:
    return {"shape": list(array.shape),
            "data": base64.b64encode(np.ascontiguousarray(array, "<f4").tobytes()).decode("ascii")}


def _decode(entry: dict) -> np.ndarray:
    data = np.frombuffer(base64.b64decode(entry["data"]), "<f4")
    return data.reshape(entry["shape"]).astype(np.float32)


class PolicyValueNet:
    """A two-headed MLP: ``predict(x)`` -> (policy over the actions, value in pixels)."""

    def __init__(self, inputs: int = features.SIZE, hidden: tuple[int, ...] = HIDDEN,
                 actions: tuple[int, ...] | None = None, seed: int = 0):
        self.actions = tuple(actions if actions is not None else (byte for _, byte in ACTIONS))
        self.inputs, self.hidden = inputs, tuple(hidden)
        rng = np.random.default_rng(seed)
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        width = inputs
        for size in self.hidden:
            # He initialisation: keeps the signal's size through ReLU layers.
            self.layers.append((rng.standard_normal((width, size)).astype(np.float32) * np.sqrt(2 / width),
                                np.zeros(size, np.float32)))
            width = size
        # Untrained heads are zero: uniform policy, value 0.
        self.policy_head = (np.zeros((width, len(self.actions)), np.float32), np.zeros(len(self.actions), np.float32))
        self.value_head = (np.zeros((width, 1), np.float32), np.zeros(1, np.float32))
        self.meta = {"discount": DISCOUNT, "value_horizon": VALUE_HORIZON, "value_scale": VALUE_SCALE,
                     "trained_on": [], "steps": 0}

    # -- running ----------------------------------------------------------------
    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw outputs for a batch ``x`` (n x inputs): policy logits (n x 6) and values (n), in pixels."""
        h = np.asarray(x, np.float32)
        for weights, bias in self.layers:
            h = np.maximum(h @ weights + bias, 0.0)
        logits = h @ self.policy_head[0] + self.policy_head[1]
        value = (h @ self.value_head[0] + self.value_head[1])[:, 0] * self.meta["value_scale"]
        return logits, value

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """For one input: the policy (probabilities over ``actions``, summing to 1) and the value."""
        logits, value = self.forward(np.asarray(x, np.float32)[None, :])
        logits = logits[0] - logits[0].max()
        policy = np.exp(logits)
        return policy / policy.sum(), float(value[0])

    @property
    def weight_count(self) -> int:
        arrays = [a for layer in (*self.layers, self.policy_head, self.value_head) for a in layer]
        return int(sum(a.size for a in arrays))

    # -- saving -------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": FORMAT, "version": 1,
            "inputs": self.inputs, "hidden": list(self.hidden), "actions": list(self.actions),
            "features": list(features.NUMBER_NAMES), "frames_stacked": features.FRAMES_STACKED,
            **self.meta,
            "layers": [{"weights": _encode(w), "bias": _encode(b)} for w, b in self.layers],
            "policy_head": {"weights": _encode(self.policy_head[0]), "bias": _encode(self.policy_head[1])},
            "value_head": {"weights": _encode(self.value_head[0]), "bias": _encode(self.value_head[1])},
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def from_dict(cls, data: dict) -> PolicyValueNet:
        if data.get("format") != FORMAT:
            raise ValueError(f"not a MaRLio AlphaZero network (format {data.get('format')!r})")
        if data["inputs"] != features.SIZE:
            raise ValueError(f"network expects {data['inputs']} inputs, features give {features.SIZE}")
        net = cls(data["inputs"], tuple(data["hidden"]), tuple(data["actions"]))
        net.layers = [(_decode(layer["weights"]), _decode(layer["bias"])) for layer in data["layers"]]
        net.policy_head = (_decode(data["policy_head"]["weights"]), _decode(data["policy_head"]["bias"]))
        net.value_head = (_decode(data["value_head"]["weights"]), _decode(data["value_head"]["bias"]))
        net.meta = {key: data[key] for key in ("discount", "value_horizon", "value_scale", "trained_on", "steps")}
        return net

    @classmethod
    def load(cls, path: str | Path) -> PolicyValueNet:
        return cls.from_dict(json.loads(Path(path).read_text()))


def load_net(spec: str) -> PolicyValueNet:
    """``untrained`` (a fresh network) or the path of a saved one."""
    if spec == "untrained":
        return PolicyValueNet()
    return PolicyValueNet.load(spec)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Make a new (untrained) network file.")
    parser.add_argument("out", help="where to save it, e.g. nets/untrained.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    net = PolicyValueNet(seed=args.seed)
    net.save(args.out)
    print(f"saved an untrained network ({net.weight_count:,} weights) to {args.out}")
