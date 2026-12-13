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

New to A\*? [concepts.md](concepts.md) explains what kind of problem Mario
is, and what A\* adds over breadth-first, Dijkstra and greedy search, with a
side-by-side video of all of them searching from the same moment.

### A\* for everyone: futures and f = g + h

`scripts/explain_futures.py` is the explainer for a general audience.
Every choice leads to *another future* (a real state of the game), shown
as a ghost Mario on the game and as a card with that state's picture.
Each future gets a two-colour bar, f = g + h in seconds: g the time spent
getting there, h the best-case time still needed. A\* explores the
smallest f first, and goes back to a future it set aside when that one
becomes the smallest. Steps are half a second here (not 4 frames) so the
futures really differ; the rest is the real planner.

```bash
uv run python scripts/explain_futures.py                 # first Goomba, then a pipe, ~2 min
uv run python scripts/explain_futures.py --scene goomba  # just the first scene
```

![Six futures, each scored with f = g + h](../../../../docs/images/astar-futures-score.png)

### Watching A\* step by step

`scripts/animate_frontier.py` replays one real search slowly enough to
follow every decision: pop the node with the smallest `f` from the queue,
try the 6 combos from it one at a time (each child is queued, pruned
because Mario dies, dropped as a duplicate, or the goal), then push the
survivors into the queue. All numbers are in pixels: `g` = frames x 3
(+360 if hurt), `h` = `goal_x - x`, `f = g + 2h`, which is the planner's
own `f` times 3, so the order is exactly A\*'s. The first steps are shown
in full, then it speeds up to the goal, and Mario plays the plan with sound.

```bash
uv run python scripts/animate_frontier.py                               # the tall pipe (269 steps)
uv run python scripts/animate_frontier.py --at-x 2000 --where ", next to three Goombas"   # children die
```

![One step of A*: the node being expanded, its 6 children and the queue](../../../../docs/images/astar-frontier-step.png)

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

![A* on World 1-1: the game, the search tree and the difficulty strip](../../../../docs/images/astar-1-1.png)

A\* doesn't search the level's map: it searches a **tree of futures**.
The root is the game now, each branch is one button combo held for 4
frames, each node is the game after those combos. So that is what the
window shows, next to the game:

- **Right, the search tree** that chose the current move. Left is now,
  right is later, one column per combo.
  - blue: explored (A\* grew this node: tried all 6 combos from it)
  - grey-blue: reused, the rest of the previous move's plan, tried first
  - green: the frontier, futures made but not grown yet
  - red with an x: Mario dies
  - yellow: the plan A\* picked. Mario plays its first combo, then searches again.
- **Left, the game**, with the search's goal as a dashed line (the right
  edge of the screen).
- **Bottom, how hard each move was**: one bar per move, as tall as the
  number of futures it tried (log scale), newest on the right. Red means
  no future reached the goal and A\* took the one that got furthest.

On open ground the tree is one straight dive with short side branches: A\*
guessed right first time. In front of the tall pipes it fans out into
hundreds of futures, and the bars jump from tens to thousands.

With `--explain N`, before each move whose search tried at least N
futures the game pauses for 3 seconds and the tree grows on screen in the
order A\* made it, so you can watch it try the obvious dive, fail, and fan
out until something gets through. (The game is silent during the pause.)
Use it with `--fresh`, otherwise most searches reuse the previous plan and
are tiny.

`--explain-decisions N` pauses at every *decision* instead: each search
that had to grow at least N new futures, rather than just follow the plan
it already had. The tree grows under a "DECISION k: A\* looks ahead"
banner, then holds with the chosen (yellow) path under "A\* picks the
yellow path". Pauses are at least `--explain-gap` game seconds apart
(default 1), so a run of searches at one obstacle gives one pause. On 1-1,
`--explain-decisions 5` pauses 9 times (57 s video):

```bash
uv run python scripts/play_astar.py --level 1-1 --explain-decisions 5 --record videos/astar-1-1-decisions.mp4 --no-render
```

At the end of the level, a **level map** is saved next to the video
(`--map`, default `<video>.map.png`): the whole level with a heat map of
every spot Mario reached in any future A\* tried, and the same bars placed
where each move was made.

![Where A* had to think on 1-1](../../../../docs/images/astar-1-1-map.png)

## Results

| Level | Result | Game time | Futures tried | Compute |
|---|---|---|---|---|
| 1-1 | cleared | 19.7 s | 25,863 | 53 s |
| 1-1 (`--fresh`) | cleared | 19.7 s | 63,977 | 118 s |
| 1-2 | cleared (through the exit pipe, out to the flag) | 21.1 s | 18,513 | 41 s |
| 1-3 (`--land-goal --rewind 400`) | cleared after dying 15 times and going back | 18.0 s | 527,849 | 674 s |
| 1-4 | cleared (reaches the axe) | 13.1 s | 5,837 | 19 s |
| 2-1 | cleared (the piranha pipe that stopped NEAT) | 24.7 s | 137,111 | 204 s |

Compute is on one core of the cloud sandbox, with three runs sharing a
4-core machine. 1-2 used to get stuck at its exit: the level goes on
through a sideways pipe, and walking into it sends x to 0 for a moment
before Mario comes out at the flag, so A\* never chose it. Now going into
a pipe counts as reaching the goal, and when Mario makes no progress for
60 moves he heads for the least-visited spot the search reached
(`play_level(stuck_moves=...)`), a small dose of Go-Explore.

1-3 (jumps between treetops) needed two opt-in options. Plain A\* died at
x ~600: the goal line sat over a gap, and a future in mid-air past it
counted as reaching the goal. With `--land-goal` the goal must be a
landing where Mario can stand still for 40 frames, and Mario finishes a
jump before searching again. That got him to x ~1,130, where he dropped to
a low treetop with no run-up for the next one: every future from there
dies. With `--rewind 400`, each death takes the run back 10 moves (5 more
each time he dies near the same spot), forbids the move played there and
searches again. It died 15 times, 8 of them at that treetop, then cleared.
The saved button list has no deaths in it: replaying it is one clean run.

For comparison, NEAT needed 67 generations (about 40 minutes on 4 cores)
for 1-1. A\* learns nothing though: it is only as good as its search on
that day, and it needs the emulator's savestates, which a human or a
network playing normally doesn't have.

The button list is saved in `runs/astar-<level>.json`. The runs above are in
`trained/astar-1-1.json`, `astar-1-2.json`, `astar-1-3.json`, `astar-1-4.json` and `astar-2-1.json`; replay one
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
| `--explain-decisions N` | off | pause at every search that grew N+ new futures, then show the chosen path |
| `--explain-gap S` | 1 | least game seconds between two pauses |
| `--land-goal` | off | the goal must be a landing Mario can stand on; finish jumps before searching again (hard levels) |
| `--rewind N` | 0 | on death, go back 10 moves (+5 per repeat nearby), forbid that move, try again; up to N times |
| `--retry-budget N` | 0 | when no way to the goal is found, search again with N more nodes |
| `--no-tree` | off | record the gameplay only |
| `--map PNG` | next to the video | the level map of where A\* searched |
| `--record`, `--no-sound`, `--fps`, `--outro` | | as in `play_neat.py`: .mp4 with sound, 10 s after the flag |

## Limits

- **Short-sighted.** It looks one screen ahead. Dead ends longer than that
  (mazes in castles, the 1-2 ceiling route) need Go-Explore.
- **Pauses can mislead it.** Something that only appears or moves after
  the plan's end (a piranha plant coming up, a Bullet Bill) is invisible
  until it's in range; re-planning every 4 frames covers most of this.
- **Nothing learned.** A\* is a baseline and a ceiling ("this level can be
  cleared with these 6 combos"), not the goal of the project.
