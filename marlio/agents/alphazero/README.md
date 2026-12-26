# AlphaZero: a neural network that guides MCTS

Plain MCTS (`marlio/agents/search/mcts/`) clears 1-1 and 1-3, but it learns
nothing: it judges every new moment by playing random running jumps, and the
next run (or the next level) starts from zero. AlphaZero adds a **neural
network** with two answers:

* **policy**: which of the 6 combos look worth trying here, so the search
  tries those first;
* **value**: how much progress Mario will still make from here, so the
  search can judge a new moment with one quick guess instead of a random
  rollout.

Then the network **learns from the search**: the moves the search chose
become the policy's targets, and the progress that really followed becomes
the value's. A better network makes a better search, which makes better
targets. That loop is AlphaZero.

This folder holds the first two steps of the plan
(`marlio-research/alphazero-network-plan.md` in the project files):

| Step | What | Where |
|---|---|---|
| 1 | What the network sees, and the network itself | `features.py`, `network.py` |
| 2 | MCTS guided by the network (`--net`) | `marlio/agents/search/mcts/planner.py` |
| 3 | Head start: train on plain MCTS's choices | *next* |
| 4 | Self-play: play, learn, repeat | *next* |
| 5 | Videos of what the network is thinking | *next* |

Nothing is trained yet: steps 1 and 2 give an **untrained** network, which
knows nothing, and a search that can use any network.

## Step 1a: what the network sees (`features.py`)

No pixels. Like MarI/O, everything comes from the game's RAM:

* **The last 4 MarI/O grids** (13x13 blocks around Mario: solid 1, enemy -1,
  empty 0), one per move, oldest first. One grid is a photo; four are a short
  clip, so the network can tell which way a Goomba walks, or whether Mario
  is rising or falling. 4 x 169 = 676 numbers.
* **12 numbers the grid can't show**: Mario's speed (left/right and up/down),
  on the ground or not, A held (he only jumps on a *new* press), B held,
  small/big/fire, where he is *inside* his 16-px block (the grid is coarse,
  but whether a jump clears a pipe is a matter of pixels), how far across the
  screen he is, and which way he faces.

That is 688 numbers. Every node of the search tree keeps its own last-4
grids, so a future the search imagines gets the clip of the moves that led
to it, not the real game's.

The grid built from the search emulator's RAM (stable-retro) is the same as
the one NEAT sees through nes-py: in `tests/test_alphazero.py`, all 130
moments where Mario stood at the same spot in both emulators gave identical
grids.

## Step 1b: the network (`network.py`)

    688 inputs -> 256 -> 128 -> policy: 6 probabilities, one per combo
                             \-> value: progress to come, in pixels

A small multi-layer perceptron with ReLU, **210,000 weights**. The value means
*the pixels Mario will still gain over the next ~100 moves (~7 s), minus 400 if
he dies, plus the flag bonus, each move's pixels counting 0.99 as much as the
move before*. It is progress *still to come*, not "Mario's x", because the
grid doesn't show where in the level Mario is. And because later pixels count
less, reaching the flag sooner is worth more, which is what plain MCTS needed
an "earlier flag" bonus for.

A new network's two heads start at **zero**: the policy is 1/6 for every
combo and the value is 0 everywhere. So an untrained network knows nothing,
but it doesn't mislead the search with random guesses either.

It runs in plain numpy (training, in step 3, will use PyTorch and save into
the same file format). Saved as JSON, like the NEAT genomes: shape and
settings readable, weights as base64.

    uv run python -m marlio.agents.alphazero.network nets/untrained.json

## Step 2: MCTS guided by the network

`MCTSPlanner(..., net=network)` (`--net` in `scripts/play_mcts.py`) changes
two of MCTS's four steps. Without a network nothing changes: plain MCTS plays
exactly the same moves as before (checked against `trained/mcts-1-1.json`).

**Select: PUCT instead of UCB1.**

    PUCT = Q + c_puct * P * sqrt(N_parent) / (1 + N_child)

`P` is the policy's probability for that combo. A combo the network likes
gets explored more. Combos not tried yet compete with the tried ones (their
`Q` is the parent's, a little lowered), so the search no longer has to try
all 6 combos at a node before going deeper: with a trained policy, it goes
deep along the likely moves.

**Roll out: replaced by the value.** A new node is scored as its x (minus the
death and damage penalties, plus the flag bonus, as before) **plus the
network's value**. One guess instead of up to 80 frames of random play.
`--rollout-mix 0.5` scores half by a random rollout and half by the value, as
AlphaGo did while its value network was still weak; it is how the next steps
can start without being blind.

**Backup** stays as it is (`--backup max` by default: the game is
deterministic, so the best future found under a move is a real one).

**The network alone**: `--net x.json --simulations 0` plays the policy's
favourite combo at every move, with no search at all. That is the test that
the network has *learned* (plain MCTS can't play without searching).

```bash
uv sync --extra sound
uv run python scripts/play_mcts.py --net untrained --no-render                     # value only
uv run python scripts/play_mcts.py --net untrained --rollout-mix 0.5 --no-render   # half rollouts
uv run python scripts/play_mcts.py --net untrained --simulations 0 --no-render     # network alone
```

### What an untrained network does on 1-1 (50 simulations per move)

| Setting | Result | Simulations | Wall time (cloud sandbox, 1 core) |
|---|---|---|---|
| Plain MCTS (no network) | cleared, 17.8 s of game | 13,350 | ~5-7 min |
| Untrained network, value only | stuck at the tall pipe (x 724) until the clock ran out | 100,000 | 6 min |
| Untrained network + half rollouts | **cleared, 18.2 s of game** | 13,700 | 7 min |
| Untrained network alone | runs right into the first Goomba (x 315) | 0 | 0.5 s |

This is what we expect before training: a value of 0 everywhere means the
search only sees the next ~1 s of progress, and the tall pipe needs a jump
whose payoff comes later. With half rollouts it plays like plain MCTS. Steps
3 and 4 are what teach the value to see past the pipe.

**Speed.** One simulation with the network (value only) takes ~3.5 ms on this
sandbox, against ~33 ms for plain MCTS on the same machine (its rollouts play
up to 80 frames): about **10x faster**. Of the 3.5 ms, the emulator (load a
savestate, play 4 frames, read Mario's info after each) is ~2.5 ms, the grid
~0.2 ms and the network ~0.1 ms. The plan's cost estimate assumed ~1.5 ms; on
this sandbox it is about twice that, so the training estimates in the plan may
be ~2x low (still under an hour or two on the Mac for 1-1, a few dollars at
most on Modal).
