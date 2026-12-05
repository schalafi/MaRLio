# A\* explained: what kind of problem Mario is, and what A\* adds over uninformed search

This page goes with the comparison video made by
[`scripts/compare_search.py`](../../../../scripts/compare_search.py): five
search strategies start from the same moment of World 1-1 (Mario in front
of the tall pipe) and their trees grow side by side.

```bash
uv run python scripts/compare_search.py --record videos/compare-1-1.mp4
```

![Five searches from the same moment](../../../../docs/images/compare-search-1-1.png)

## 1. What kind of problem is Mario?

AI textbooks (Russell & Norvig, *AI: A Modern Approach*, chapter 2)
describe a task environment by a few properties. They decide which
algorithms can work at all.

| Property | Super Mario Bros. | What it means for us |
|---|---|---|
| **Observable?** | *Partially* from the screen: one frame doesn't show speeds, enemies off screen, hidden blocks or the random-number state. *Fully* for our planner, which reads the whole console state (2 KB of RAM) and can save and load it. | NEAT sees only a 13×13 grid, so for NEAT it's partially observable. A\* works on the full state, which is why it can plan exactly. |
| **Deterministic or stochastic?** | **Deterministic.** The NES is a deterministic machine; SMB's "randomness" is a pseudo-random counter in RAM, advanced every frame. The same buttons from the same state always give the same game. | A plan found in the search works when played for real, and a saved button list replays frame-exactly. It only *looks* stochastic if the start timing varies (a random delay changes the counter). |
| **Episodic or sequential?** | **Sequential.** Each move changes what's possible later; a jump can't be taken back. | We must plan *sequences* of moves, which is what a search tree is. |
| **Static or dynamic?** | **Dynamic** in real time (60 frames a second), but **static while we think**: the emulator is paused during the search. | A\* can take as long as it likes per move. A human or a network can't; that's the honest limit of search agents. |
| **Discrete or continuous?** | **Discrete**: frames, 6 button combos, RAM bytes. But the number of states is astronomically large. | Classic graph search applies, but no table of all states is possible: the graph is discovered by playing it. |
| **Single or multi-agent?** | **Single agent.** Goombas and Koopas follow fixed scripts; they don't plan against Mario. | No adversarial search (minimax) needed. |
| **Known or unknown model?** | **Known**, as a simulator: we can't write the physics down as equations, but the emulator predicts every outcome exactly. | Search only needs to *ask* "what happens if…?", which the emulator answers. |

## 2. Mario as a search problem

A search problem has five parts. In our code:

- **State**: a savestate of the console (13 KB). `Game.save()` / `load()`.
- **Actions**: 6 button combos ([`actions.py`](../actions.py)), each held 4 frames.
- **Transition model**: the emulator. A child node is made by loading the
  parent's savestate and *playing* the combo.
- **Goal test**: Mario at the right edge of the screen and still alive a
  moment later (or the flag).
- **Path cost `g`**: frames used, plus 120 if Mario gets hurt. Death ends a branch.

All five strategies below run *the same loop*
([`planner.py`](planner.py)): take a node from the frontier, try the 6
combos from it (**expand** it), put the new nodes in the frontier. The
only difference is **which node they take next**:

| Strategy | Takes next | Uses the goal? |
|---|---|---|
| Breadth-first | the oldest node: fewest moves from now | no (uninformed) |
| Uniform-cost (Dijkstra) | the smallest `g`: fewest frames so far | no (uninformed) |
| Greedy best-first | the smallest `h`: looks closest to the goal | only `h` |
| A\* | the smallest `f = g + h` | both |
| Weighted A\* (what we play with) | the smallest `f = g + 2h` | both, trusting `h` more |

`h` is the heuristic: the frames Mario would still need if nothing were in
the way, `(goal_x - x) / 3`, because 3 pixels per frame is his top running
speed.

## 3. Results from the tall pipe

Same moment (World 1-1, x 692, goal x 811), same budget of 20,000 futures each:

| Strategy | Reached the goal | Nodes grown | Nodes made | Plan length | Shortest? |
|---|---|---|---|---|---|
| Breadth-first | no, budget used up | 3,334 | 20,004 | - | - |
| Uniform-cost (Dijkstra) | no, budget used up | 3,334 | 20,004 | - | - |
| Greedy best-first | yes | 42 | 247 | 116 frames (29 moves) | no |
| A\* | yes | 1,296 | 7,771 | 68 frames (17 moves) | yes |
| Weighted A\* (ours) | yes | 269 | 1,609 | 68 frames (17 moves) | yes |

Given 15 times more, **300,000 futures (50,000 grown, 7 minutes)**,
breadth-first still doesn't reach the goal: its deepest futures are 14
moves ahead, and the shortest way through needs 17. A\* needed 1,296
grown, weighted A\* 269.

## 4. What A\* adds over uninformed search

**Uninformed search wastes effort in every direction.** Breadth-first
grows every future one move deep, then every future two moves deep, and
so on, including running left, standing still and jumping on the spot. With
6 combos and the shortest way through 17 moves deep, that's up to 6¹⁷ ≈ 1.7
× 10¹³ futures without any pruning. In the video its tree stays shallow
(10 moves) and wide, while the goal needs 17: it never gets there.
*Uniform-cost* is the same here, because every move costs the same 4
frames: when all steps cost the same, Dijkstra *is* breadth-first. (They'd
differ if some moves cost more, like getting hurt.) Both are **complete**
(they'd find a way eventually) and **optimal** (the first way found is the
shortest), just hopelessly slow.

**A heuristic gives direction.** *Greedy* best-first only looks at `h`:
it runs at the pipe, gets blocked, tries the next closest-looking thing,
and gets through after just 42 expansions, but by a clumsy route, 116
frames instead of 68. Fast, **not optimal**, and on a harder level it can
be lured into dead ends.

**A\* combines both: `f = g + h`.** `g` keeps it honest (a long detour
costs more), `h` points it at the goal (running left looks bad straight
away). It finds the 68-frame plan, the same as breadth-first would, after
1,296 expansions instead of the many thousands breadth-first needs.

The concepts that make this work:

- **Admissible heuristic.** `h` must never *overestimate* the cost still to
  go. Ours divides the distance by Mario's top speed, so the real remaining
  time is always at least `h`. With an admissible `h`, A\* is **optimal**:
  the first plan to reach the goal is the shortest.
- **Consistent heuristic.** Also, `h` never drops by more than the cost of
  one move (a 4-frame move covers at most 12 px, so `h` falls by at most 4).
  That makes `f` never decrease along a path, so a node never needs growing
  twice.
- **Closed set (graph search).** Many button sequences put Mario at the
  same spot at the same speed. Only the cheapest is kept; the rest are
  duplicates. This turns an exponential *tree* into a much smaller *graph*.
  Ours treats spots within 2 px as the same, a small approximation that
  saves a lot.
- **Weighted A\* (`f = g + w·h`, w = 2).** Trusting `h` more makes A\*
  greedier: here the same 68-frame plan with 269 expansions instead of
  1,296, about 5× less work. The price: the plan is guaranteed to be at
  most `w` times the shortest (bounded suboptimal), no longer always the
  shortest.

And what we add because Mario is a game, not a map:

- **Re-planning every move (receding horizon).** The goal is only the
  screen's edge; new enemies keep appearing. A\* plans to the edge, plays
  one move, and plans again.
- **Plan reuse.** The rest of the last plan is tried first, so most moves
  need a few dozen nodes, not hundreds.
- **Pruning deaths early.** A branch where Mario dies, or is inside a pit
  and doomed, is dropped at once.
- **A budget.** At most 2,000 futures per move. If none reaches the goal,
  head for the one that got furthest and is still alive.

## 5. Reading the comparison video

- **Top left**: the moment every search starts from; the dashed line is the goal.
- **Each tree**: left is now, right is later, one column per move; the same
  scale for all five, and the dashed vertical line is the depth of the
  shortest way through (17 moves).
- **Colours**: each branch is coloured by the combo it plays (legend at the
  bottom). Solid branches were grown; faded ones are the frontier, made but
  waiting. Red with an x: Mario dies.
- **Time**: every strategy has grown the same number of nodes at each
  instant (counter top right), on a log scale so the first steps are
  visible. A white thick line appears when a strategy reaches the goal: its plan.

Watch for: greedy diving deep almost at once; breadth-first and Dijkstra
growing a wide, shallow fan that never reaches the dashed line; A\* fanning
out at the pipe (the part where `h` is wrong: the pipe is in the way) and
then running straight once over it.

## 6. To learn more

1. [Red Blob Games: Introduction to A\*](https://www.redblobgames.com/pathfinding/a-star/introduction.html): breadth-first, Dijkstra, greedy and A\* interactively. Start here.
2. Russell & Norvig, *Artificial Intelligence: A Modern Approach*, chapter 2 (environment types) and chapter 3 (solving problems by searching: uninformed and informed search, admissibility, consistency).
3. [Amit's A\* pages](https://theory.stanford.edu/~amitp/GameProgramming/AStarComparison.html): heuristics and weighted A\* in games.
4. Togelius, Karakovskiy & Baumgarten, *The 2009 Mario AI Competition* (IEEE CEC 2010), and [Baumgarten's A\* code](https://www.github.com/jumoel/mario-astar-robinbaumgarten), the Mario A\* ours follows.
