# MCTS: Monte Carlo Tree Search (planned)

Not built yet. This is the plan, so the folder structure is clear.

## The idea

A\* needs a guess of "how far from the goal" (`h`). Monte Carlo Tree Search
needs none: it finds out how good a move is by *playing on* after it,
many times, and averaging. Each simulation:

1. **Select**: walk down the tree from the root, at each node picking the
   child with the best mix of "worked well so far" and "tried rarely"
   (the UCB1 formula).
2. **Expand**: add one new child (a combo not tried yet from that node).
3. **Roll out**: from that child, play on for a short while (random combos,
   or simply "run right"), and score the result with
   [`marlio/fitness.py`](../../../fitness.py): progress, coins, kills,
   minus damage and death.
4. **Back up**: add the score to every node on the way back to the root.

After N simulations, play the move tried most often, and search again.

This is AlphaZero with the network taken out (uniform move choice, rollout
instead of a value estimate), so it is step 2 of the
[AlphaZero plan](../../../../NEXT_FRONTIER.md): it tests the whole tree and
savestate machinery before any network is involved, and later tells us how
much the network adds.

Reference: Jacobsen, Greve & Togelius, *Monte Mario: Platforming with MCTS*
(GECCO 2014), which also lists the tweaks that made MCTS work on Mario
(macro actions, partial expansion, "roulette wheel" selection, ...).

## How it will use this folder

- `Game` (savestates) and `ACTIONS` (the 6 combos) as A\* does.
- Nodes keep `parent`, `trail`, `status`, so `SearchDisplay` draws the tree.
  The picture will look different from A\*'s: rollouts spray out in all
  directions, and the most-visited branch is drawn thicker.
- `scripts/play_mcts.py` with the same `--record` (sound) and 10 s outro.

## Questions to settle when we build it

- Rollout policy: random, or "run right with random jumps"? (The second is
  the usual Mario choice.)
- Simulations per move (32-200) and rollout length (10-30 combos).
- Reuse the subtree under the move played, like A\* reuses its plan.
