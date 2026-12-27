# MCTS: Monte Carlo Tree Search

MCTS clears **World 1-1** and **World 1-3** with no knowledge of the level,
no distance guess and no training: only the emulator, 50 simulations before
every move, and random running jumps.

| Level | Game time | Deaths (rewinds) | Simulations | Wall time (1 core) | A\* for comparison |
|---|---|---|---|---|---|
| 1-1 | 17.8 s | 0 | 13,350 | ~5 min | 19.7 s, 0 rewinds |
| 1-3 | 13.8 s | 0 | 10,350 | ~3.5 min | 18.0 s, 15 rewinds, ~12 min |

Plain MCTS (`--no-graft`, see "Keep the rollouts that break records"
below) clears both too, but takes 18.1 s on 1-1 and 15.9 s on 1-3.

```bash
uv sync --extra sound
uv run python scripts/play_mcts.py                                   # 1-1, in a window
uv run python scripts/play_mcts.py --level 1-3 --rewind 400          # 1-3 (it needs no rewind, but it's there)
uv run python scripts/play_mcts.py --level 1-1 --record videos/mcts-1-1.mp4 --no-render
uv run python scripts/play_mcts.py --plan trained/mcts-1-3.json --no-tree --record videos/mcts-1-3-clean.mp4
```

The run is deterministic (`--seed 0` for the random rollouts), so these
commands give the same game every time. `trained/mcts-1-1.json` and
`trained/mcts-1-3.json` are the buttons played; `--plan` replays them
instantly.

## The idea

A\* needs a guess of "how far from the goal" (`h`) and always grows the
future that looks best by that guess. MCTS needs no guess: it finds out how
good a move is by **playing on after it**, many times, and seeing how it
ends. Before every move it runs 50 **simulations**, each with four steps:

1. **Select.** Start at the root (the game now) and walk down the tree. At
   each node pick the child with the highest UCB1 score

       UCB1 = Q + c * sqrt(ln N_parent / (N_child + 1))

   `Q` is how good that child's futures turned out (scaled to 0..1), `N`
   how often each was visited. The first term **exploits** moves that
   worked, the second **explores** moves that were tried rarely; `c`
   (0.5) sets the mix.
2. **Expand.** At the first node that still has a combo it hasn't tried,
   try one: load that node's savestate, hold the combo for 4 frames, and
   add the result as a new child.
3. **Roll out.** From the new child, play on with a cheap *default policy*
   until the simulation is 20 moves (80 frames, 1.3 s) from the root, or
   Mario dies. The policy runs right and jumps now and then, holding each
   jump 1-6 moves, because a longer press of A means a higher jump; that
   way random rollouts find both the hop over a Goomba and the tall jump
   onto a pipe. Then **score** where it ended, in pixels: Mario's x, minus
   400 if he died, minus 200 if he got hurt, plus 2,000 for the flag (the
   same terms as `marlio/fitness.py`).
4. **Back up.** Walk back up to the root and add the score to every node on
   the way: its visit count goes up by one, and its `Q` takes the score
   into account.

After the 50 simulations, play the root's **most-visited** child: MCTS
visits a move more the better it keeps turning out, so the visit count is
its confidence. Then keep the subtree under that move and search again from
there; each move starts with the work of the last one.

## Choices that made it work on Mario

**Keep the best score, not the average (`--backup max`).** The textbook
MCTS averages the scores below a node. In Mario that is far too pessimistic:
from a good spot most *random* rollouts still run into a Goomba, so the
average says "dangerous" even when one way through exists. The game is
deterministic, so a future that worked once will work again, and the best
score is the true value. With the average, Mario hardly moved (x 122 after
50 moves); with the best score he cleared 1-1. `--backup mean` is there to
show the difference.

**Keep the rollouts that break records (`--no-graft` turns it off).**
A rollout is played and then forgotten: only its score goes into the tree.
When one finds something new, like the exact jump onto a moving platform,
the tree has to find those moves again by chance before it can play them.
So when a rollout beats every score so far, its moves are added to the
tree as a branch (one savestate per move, cheap). On 1-3 this took MCTS
from 15.9 s of game time to 13.8 s.

**Sooner at the flag is better.** Reaching the flag gives +2,000, plus 12
px for every move to spare before the horizon. Without that bonus every
way that reaches the flag scores the same, and with grafting there are
many, so Mario dawdled in front of the flag: the first 1-3 run took 34.1 s,
19 of them spent wandering on the last staircase.

**Death ends a branch, and a dead end is dead.** A child where Mario dies
is never grown, and once every combo from a node dies, the node is marked
dead too, so selection stops walking into it. This is how the tree learns
that a pit is a pit.

**Scores scaled by the lowest and highest seen** (as MuZero does), so `c`
works the same at x 100 and at x 3,000.

**Macro actions.** The same 6 combos x 4 frames as A\*: fewer, longer
decisions keep the tree small enough that 50 simulations go somewhere.

**A fixed horizon.** Every simulation ends 20 moves after the root, tree
part plus rollout, so all scores compare futures of the same length.

## Why 1-3 is easier for MCTS than for A\*

A\* aims at a goal line at the right edge of the screen and picks the
fastest way to reach it. On 1-3 that line often sits over a gap, so A\*
finds "fast" futures that are still in the air past the line and only
later turn out to fall; it needed a landing check and 15 whole-level
rewinds. MCTS has no goal line: every simulation plays on to 1.3 s after
the root, so a jump that lands in a pit scores -400 and is avoided, and a
jump that lands on a platform keeps going right. It never died on 1-3.

## The picture

`SearchDisplay` (shared with A\*) draws the tree beside the game:

- **blue**: grown nodes (have children), **green**: leaves, **red** with
  an x: Mario dies;
- **dotted grey**: the rollout played from each leaf, to where it ended
  (dark red with an x if Mario died in it);
- **thickness**: visits, so the branch MCTS keeps coming back to is thick;
- **yellow**: the most-visited path, whose first move is played.

The difficulty strip under it shows the tree size per move (it grows when
the reused subtree is big), and `--map` saves the whole-level heat map.

## The four steps, animated

`scripts/animate_mcts.py` slows one search down (1-1, between the pipes,
50 simulations) so each step can be followed: the selected path lights up
in the tree, the new node pops in, the rollout plays as the real game and
its path stays on the picture (green: Mario survived, red: he died), and
the backup lights each node on the way to the root. The table under the
tree shows the root's six moves: visits and best score, and while
selecting, the UCB sum (how good + exploration bonus) that picks one. At
the end MCTS plays its most-visited move and goes on for real.

```bash
uv run python scripts/animate_mcts.py --record videos/mcts-steps-1-1.mp4
uv run python scripts/animate_mcts.py --at-x 200 --where ", before the first Goomba"
```

The first 6 simulations have no choice to make (the root still has
untried moves), so the default shows simulations 1-2 and 7-9 in full.

## Files

- `planner.py`: `MCTSPlanner` (select, expand, rollout, back up, `advance`
  to keep the subtree), `Node`, `SearchResult`.
- `agent.py`: `play_level`, search then move, with optional whole-level
  rewind (same as A\*'s); runs are saved as `PlayResult` and replayed with
  `astar.agent.replay`.
- `animation.py` + `scripts/animate_mcts.py`: the four-step animation.
- `scripts/play_mcts.py`: watch, record (with sound and the 10 s outro),
  replay.

## How this leads to AlphaZero

AlphaZero is this loop with two changes: a network's guess of each move's
chance (the *policy*) biases step 1, and a network's guess of the score (the
*value*) replaces the rollout in step 3. So this MCTS is step 2 of the
[AlphaZero plan](../../../../NEXT_FRONTIER.md), and the baseline that shows
what the network adds.

Reference: Jacobsen, Greve & Togelius, *Monte Mario: Platforming with MCTS*
(GECCO 2014). Its tweaks for Mario include macro actions and "mixmax"
backups (mixing the best score into the average); ours goes all the way
to the best score.

## With a neural network (AlphaZero)

`--net` guides this same search with a policy/value network: PUCT
instead of UCB1, and the network's value instead of the random rollouts.
Without `--net` nothing changes. See `marlio/agents/alphazero/README.md`.
