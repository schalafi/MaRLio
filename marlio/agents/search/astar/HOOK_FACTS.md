# Hook facts for the A\* series

Short, checked facts for titles, hooks and voice-over. Every number
comes from a real run of the code in this folder (World 1-1 unless
another level is named). Measured December 2026.

## The headline numbers

- **A\* clears 1-1 in 19.7 s of game time**, and searches 25,863 futures
  along the way (53 s of compute on one cloud core).
- **A\* clears 1-2 in 21.1 s of game time** (18,513 futures, 41 s of
  compute). The fix: going into a pipe counts as reaching the goal.
  Before that, A\* got stuck at the exit pipe, because while Mario goes
  into it his x drops to 0.
- **It also clears 1-4** (13.1 s) and **2-1** (24.7 s). In 2-1 it gets
  past the piranha pipe that stopped NEAT.
- **NEAT needed 67 generations** (about 40 minutes on 4 cores) to learn
  1-1. A\* learns nothing at all: it only looks ahead, before every
  move.

## How it thinks

- **Before every move, A\* imagines the future.** It tries 6 button
  combos, each held for 4 frames (1/15 of a second), on a copy of the
  game, and it does this again before each move.
- **It looks one screen ahead.** The goal line is the right edge of the
  screen, 8 to 20 moves away.
- **f = g + h.** g is the time spent so far, and h is the best-case time
  still needed (the distance left at Mario's top speed, 3 px per frame).
  The future with the smallest f is explored first. We play with
  f = g + 2h: trusting the guess more is about 5 times faster here and
  finds the same plan.

## Why every move doesn't score the same

All six moves cost the same: 4 frames, or 12 px. Only h, the distance
left, separates them. These are real scores from 1-1 at x 300 on flat
ground, in pixels (f = g + 2h):

| Move | Mario's x after 4 frames | f |
|---|---|---|
| run right | 312 | 244 |
| run right + jump | 312 | 244 (tie, picked) |
| jump | 312 | duplicate of the one above |
| nothing | 311 | 246 |
| run left + jump | 311 | 246 |
| run left | 310 | 248 |

- **Momentum:** in 4 frames, even "run left" still drifts right.
- **Ties:** run and run + jump tie, and the newest wins. That's why A\*
  hops on flat ground: the hop costs nothing.
- **The straight dive:** on open ground, the best child is always grown
  next, so the search tree is a single thin line. It only fans out where
  something blocks the way.

## How hard a move is

- **The difficulty bar counts futures made per move.** Every child
  counts: kept, died, or merged as a duplicate. About 1 in 6 of them is
  explored further. The cap is 2,000 per move. A red bar means no way to
  the goal line was found.
- **The worst case is b^d:** 6 combos, d moves deep. 6^10 ≈ 60 million.
  For the tall pipe in 1-1 (17 moves), 6^17 ≈ 17 trillion.
- **What A\* actually makes:** 1,610 futures at the tall pipe, an
  *effective branching factor* of about 1.5 instead of 6. On open ground
  it makes about 6 per move of depth, close to 1.
- **Breadth-first search** (no guess, h = 0) made 300,000 futures at the
  same pipe and still hadn't reached the 17 moves needed.
- **At the tall pipe, from the same moment and with the same goal:**

| Search | Futures explored | Plan |
|---|---|---|
| Breadth-first | no plan after 300,000 made | none |
| Dijkstra (uniform cost) | no plan after 300,000 made | none |
| Greedy (h only) | 42 | 116 frames (clumsy) |
| A\* (f = g + h) | 1,296 | 68 frames (shortest) |
| Weighted A\* (f = g + 2h) | 269 | 68 frames (shortest) |

- **Two things shrink the tree:** the guess h, which points the search
  at the goal (a perfect h would make it a straight line), and removing
  duplicates. Many button sequences put Mario in the same spot at the
  same speed, so the tree becomes a much smaller graph.

## Lines that work as hooks

- "This Mario has never practised. He just imagines 25,000 futures,
  and wins."
- "17 trillion possible futures. A\* looked at 1,610."
- "Breadth-first gave up after 300,000 tries. A\* needed 269."
- "Mario hops on flat ground for no reason. Here's the math behind it."
- "The pipe that broke our AI: going in sends Mario's position to zero."
- "On 1-3 Mario died 15 times, went back in time each time, and the final
  run has no deaths in it." (527,849 futures, 18.0 s of game time.)
- "Some spots are traps: once Mario drops to the low treetop, every
  future dies. A\* alone can't see that far back. Rewinding can."
