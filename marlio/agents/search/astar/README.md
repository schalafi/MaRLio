# A\*: planning Mario's moves on the emulator

This is a Python version of the idea behind Robin Baumgarten's A\* Mario,
which won the 2009 Mario AI Competition: before every move, search the
future with A\* and play the first step of the best path found.

```bash
uv sync --extra sound                       # A* needs stable-retro
uv run python scripts/play_astar.py         # World 1-1, in a window
uv run python scripts/play_astar.py --level 1-4
uv run python scripts/play_astar.py --record videos/astar-1-1.mp4 --no-render
uv run python scripts/play_astar.py --fresh --explain 500 --record videos/astar-1-1-explained.mp4 --no-render
uv run python scripts/play_astar.py --plan trained/astar-1-1.json    # replay, no search
```

## The idea

A\* is the classic shortest-path algorithm (Hart, Nilsson & Raphael, 1968),
the one GPS route planners descend from. It needs three things:

- **Nodes and edges.** Here a node is a moment of the game. Its children
  are that moment after each of the 6 button combos in
  [`../actions.py`](../actions.py), held for 4 frames: run right, run right
  + jump, jump, nothing, run left, run left + jump. Making a child means
  *playing* those 4 frames on the emulator from the parent's savestate, so
  the tree knows exactly what would happen: where Mario lands, which enemy
  hits him, which pit he falls into.
- **A cost so far, `g`.** The frames used to get there. Getting hit costs
  120 frames extra. Dying removes the node.
- **A guess of the cost still to go, `h`.** The frames Mario needs to reach
  the goal if nothing were in the way: distance / top speed (3 px per
  frame). The goal is the right edge of the screen.

A\* keeps a *frontier* of nodes not yet grown and always grows the one with
the smallest `f = g + w·h`: the future that, as far as it can tell, reaches
the goal soonest. With `w = 1` and an `h` that never overestimates, the
first path to reach the goal is the fastest one. We use `w = 2`
(*weighted* A\*): it trusts `h` more and dives straight at the goal, giving
a slightly less perfect path with 5-20 times fewer nodes.

Then the move:

1. Save the game now (the root).
2. Search from it until a node reaches the goal, or 2,000 nodes were made.
   Without a path to the goal, take the node that got furthest right.
3. Load the root again and play the first combo of that path for real.
4. Repeat from the new moment. The rest of the plan is tried first in the
   next search (`seed`), which usually reaches the new goal after a couple
   of dozen nodes.

Two details make it practical:

- **Closed set.** Many button sequences put Mario at the same spot (to 2
  px) at the same speed. Only the cheapest is grown; the others are marked
  `duplicate`. Without this, the tree grows the same jump a hundred ways.
- **Pits.** The game notices a pit death only once Mario has left the
  screen. `Game.info()` calls him dead once his sprite is below the ground,
  so the search drops those futures as soon as they are hopeless.

Everything is in [`planner.py`](planner.py) (one search) and
[`agent.py`](agent.py) (searching and playing a whole level, saving and
replaying the buttons).

## Reading the picture

![A* searching over World 1-1](../../../../docs/images/astar-1-1.png)

- **thin white lines**: futures A\* played out. Each one is the real path
  Mario would take, frame by frame.
- **red lines with an x**: futures where Mario dies.
- **white dots**: the frontier, futures not grown yet.
- **thick yellow line**: the plan. Mario plays its first 4 frames, then A\*
  searches again.
- **dashed yellow line**: the goal (right edge of the screen).
- The box: nodes tried for this move, dead ends, plan length.

With `--explain N`, before each move whose search tried at least N
futures the game pauses for 3 seconds and the tree grows again on screen
in the order A\* explored it, so you can watch it try the obvious path,
hit the obstacle, and fan out until it finds the way round. (The game is
silent during the pause.) Use it with `--fresh`, otherwise most searches
reuse the previous plan and are tiny.

## Results

| Level | Result | Game time | Futures tried | Compute |
|---|---|---|---|---|
| 1-1 | cleared | 19.7 s | 25,863 | 53 s |
| 1-1 (`--fresh`) | cleared | 19.7 s | 63,977 | 118 s |
| 1-2 | not cleared: stuck, stopped after 28 min | | | |
| 1-3 | dies at x ~600 (the treetop jumps) | | | |
| 1-4 | cleared (reaches the axe) | 13.1 s | 5,837 | 19 s |
| 2-1 | cleared (the piranha pipe that stopped NEAT) | 26.2 s | 201,164 | 289 s |

Compute is on one core of the cloud sandbox, with three runs sharing a
4-core machine. 1-2 and 1-3 are the next things to look at: 1-2 has the
pipe entrance and ceiling, 1-3 has jumps between treetops where a
screen-wide goal often sits over the void.

For comparison, NEAT needed 67 generations (about 40 minutes on 4 cores)
for 1-1. A\* learns nothing though: it is only as good as its search on
that day, and it needs the emulator's savestates, which a human or a
network playing normally doesn't have.

The button list is saved in `runs/astar-<level>.json`. The runs above are in
`trained/astar-1-1.json`, `astar-1-4.json` and `astar-2-1.json`; replay one
with `--plan` (instant, frame-exact).

## Settings

| Flag | Default | Meaning |
|---|---|---|
| `--budget` | 2000 | most nodes per move; more finds harder ways through, slower |
| `--weight` | 2.0 | `w` of weighted A\*; 1 is classic A\* (slow), higher is greedier |
| `--horizon` | screen edge | how far ahead the goal is, in pixels |
| `--commit` | 1 | moves played per search |
| `--fresh` | off | don't reuse the last plan (slower, shows whole searches) |
| `--explain N` | off | pause and grow the tree for searches of N+ nodes |
| `--record`, `--no-sound`, `--fps`, `--outro` | | as in `play_neat.py`: .mp4 with sound, 10 s after the flag |

## Limits

- **Short-sighted.** It looks one screen ahead. Dead ends longer than that
  (mazes in castles, the 1-2 ceiling route) need Go-Explore.
- **Pauses can mislead it.** Something that only appears or moves after
  the plan's end (a piranha plant coming up, a Bullet Bill) is invisible
  until it's in range; re-planning every 4 frames covers most of this.
- **Nothing learned.** A\* is a baseline and a ceiling ("this level can be
  cleared with these 6 combos"), not the goal of the project.
