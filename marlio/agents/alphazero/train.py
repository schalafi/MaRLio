"""Training the network: nudge its weights so its answers match the targets.

For every sample the network gets two marks:

* **policy loss** (cross-entropy): how surprised the network's policy is by
  the search's choice. If the search spent 40 of 50 simulations on "run right
  + jump" and the network gave that combo only 10%, the loss is high.
* **value loss**: how far the network's value is from the progress that
  really followed, in units of 100 px (``VALUE_SCALE``). Squared for small
  misses, growing only in proportion beyond 100 px (the *Huber* loss), so
  the few samples right before the flag (worth +2,000 px) don't drown out
  all the others.

Training repeats: take a small batch of samples (``batch``), work out which
way each weight should move to lower the two losses (backpropagation), and
move it a little (the Adam optimiser, step size ``lr``). A tiny pull towards
zero on every weight (``weight_decay``) stops it memorising single samples.
One pass over all samples is an **epoch**.

Some samples are kept aside (whole stretches, ``validation``) and never
trained on. Their loss tells whether the network learned something general
or only memorised the stretches it saw. The weights from the epoch with the
lowest validation loss are kept.

Written in plain numpy (about 100 lines of maths for a 3-layer network), so
there is nothing to install and every step is visible; the network file is
the same one ``--net`` loads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marlio.agents.alphazero.network import PolicyValueNet

HUBER = 1.0     # value misses beyond this (x 100 px) count in proportion, not squared


@dataclass
class Losses:
    policy: float
    value: float
    agree: float        # share of samples where the network's top combo is the search's top combo
    value_error: float  # average error of the value, in pixels

    @property
    def total(self) -> float:
        return self.policy + self.value


def _params(net: PolicyValueNet) -> list[np.ndarray]:
    arrays = []
    for weights, bias in net.layers:
        arrays += [weights, bias]
    return arrays + [*net.policy_head, *net.value_head]


def _forward(net: PolicyValueNet, x: np.ndarray):
    activations = [x]
    h = x
    for weights, bias in net.layers:
        h = np.maximum(h @ weights + bias, 0.0)
        activations.append(h)
    logits = h @ net.policy_head[0] + net.policy_head[1]
    value = (h @ net.value_head[0] + net.value_head[1])[:, 0]      # in units of value_scale
    return activations, logits, value


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def evaluate(net: PolicyValueNet, x: np.ndarray, policy: np.ndarray, value: np.ndarray,
             value_weight: float = 1.0) -> Losses:
    """The losses on these samples, without training."""
    _, logits, v = _forward(net, x)
    p = _softmax(logits)
    scale = net.meta["value_scale"]
    ce = float(-(policy * np.log(p + 1e-9)).sum(axis=1).mean())
    miss = np.abs(v - value / scale)
    mse = float(np.where(miss <= HUBER, 0.5 * miss ** 2, HUBER * (miss - 0.5 * HUBER)).mean()) * value_weight
    agree = float((p.argmax(axis=1) == policy.argmax(axis=1)).mean())
    return Losses(ce, mse, agree, float(np.abs(v * scale - value).mean()))


def train_step(net: PolicyValueNet, x, policy, value, state: dict, lr: float, weight_decay: float,
               value_weight: float) -> None:
    """One batch: backpropagation, then an Adam step on every weight."""
    n = len(x)
    activations, logits, v = _forward(net, x)
    scale = net.meta["value_scale"]
    d_logits = (_softmax(logits) - policy) / n                    # cross-entropy through softmax
    d_v = (value_weight / n) * np.clip(v - value / scale, -HUBER, HUBER)   # Huber loss
    h = activations[-1]
    grads_heads = [h.T @ d_logits, d_logits.sum(0), h.T @ d_v[:, None], np.array([d_v.sum()])]
    d_h = d_logits @ net.policy_head[0].T + d_v[:, None] @ net.value_head[0].T
    grads_layers = []
    for i in range(len(net.layers) - 1, -1, -1):
        d_h = d_h * (activations[i + 1] > 0)                       # through ReLU
        grads_layers = [activations[i].T @ d_h, d_h.sum(0)] + grads_layers
        d_h = d_h @ net.layers[i][0].T
    grads = grads_layers + grads_heads

    # Adam: a running average of each gradient (m) and of its square (s).
    state["t"] += 1
    b1, b2, t = 0.9, 0.999, state["t"]
    for i, (param, grad) in enumerate(zip(_params(net), grads)):
        if param.ndim == 2:
            grad = grad + weight_decay * param
        m = state["m"][i] = b1 * state["m"][i] + (1 - b1) * grad
        s = state["s"][i] = b2 * state["s"][i] + (1 - b2) * grad * grad
        param -= lr * (m / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + 1e-8)


def train(net: PolicyValueNet, data: dict, epochs: int = 40, batch: int = 256, lr: float = 1e-3,
          weight_decay: float = 1e-4, value_weight: float = 1.0, validation: float = 0.15,
          seed: int = 0, log=print, keep_best: bool = True) -> list[dict]:
    """Train ``net`` on ``data`` (from ``load_samples``). Returns one row per epoch.

    ``keep_best``: end with the weights of the epoch with the lowest held-out
    loss (for the head start); otherwise with the last epoch's (self-play,
    where every round brings new games anyway).
    """
    rng = np.random.default_rng(seed)
    groups = np.unique(data["group"])
    held = set(rng.choice(groups, size=max(1, round(validation * len(groups))), replace=False).tolist())
    val = np.isin(data["group"], list(held))
    tr = ~val
    x, policy, value = data["x"], data["policy"], data["value"]
    log(f"training on {tr.sum():,} samples from {len(groups) - len(held)} stretches, "
        f"validating on {val.sum():,} from {len(held)}")
    state = {"t": 0, "m": [np.zeros_like(p) for p in _params(net)], "s": [np.zeros_like(p) for p in _params(net)]}
    rows, best, best_weights = [], np.inf, None
    train_index = np.flatnonzero(tr)
    for epoch in range(epochs + 1):
        if epoch:
            rng.shuffle(train_index)
            for start in range(0, len(train_index), batch):
                b = train_index[start:start + batch]
                train_step(net, x[b], policy[b], value[b], state, lr, weight_decay, value_weight)
        t_loss = evaluate(net, x[tr], policy[tr], value[tr], value_weight)
        v_loss = evaluate(net, x[val], policy[val], value[val], value_weight)
        rows.append({"epoch": epoch, "train_policy": t_loss.policy, "train_value": t_loss.value,
                     "val_policy": v_loss.policy, "val_value": v_loss.value, "val_agree": v_loss.agree,
                     "val_value_error_px": v_loss.value_error})
        log(f"epoch {epoch:3d}: train policy {t_loss.policy:.3f} value {t_loss.value:.3f} | "
            f"held-out policy {v_loss.policy:.3f} value {v_loss.value:.3f}, "
            f"top combo agrees {v_loss.agree:.0%}, value off by {v_loss.value_error:.0f} px")
        if v_loss.total < best:
            best, best_weights = v_loss.total, [p.copy() for p in _params(net)]
            rows[-1]["kept"] = True
    if keep_best:
        for param, saved in zip(_params(net), best_weights):
            param[...] = saved
    return rows
