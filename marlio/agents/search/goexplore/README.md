# Go-Explore (planned)

Not built yet. This is the plan, so the folder structure is clear.

## The idea

Go-Explore (Ecoffet et al., Uber AI, 2019) was the first method to beat
Montezuma's Revenge and Pitfall, games full of dead ends where "go right"
is the wrong advice. That's exactly where NEAT got stuck on 1-2 and 2-1.
It has two phases.

**Phase 1, explore.** Keep an *archive* of *cells*: coarse summaries of
where Mario has been, for example (x / 16, y / 16, area, power). For each
cell keep the best savestate that reached it. Then repeat:

1. Pick a cell, preferring ones that are new or rarely chosen.
2. **Go**: load its savestate (instant: no need to play back to it).
3. **Explore**: play random combos from there for a while.
4. Every cell reached that isn't in the archive, or reached faster than
   before, goes in with its savestate.

Stepping stones are never lost, so the search can wait for a piranha plant,
back off, take a detour, then carry on from there next time. Our NEAT
"practice starts" were a small version of this.

**Phase 2, robustify.** Train a network (imitation, or PPO started from
points along the best run, moving the start backwards) so a learned
player can repeat the win without savestates. That's what makes it
learning, not only search; it can come after phase 1 works.

## How it will use this folder

- `Game` for savestates, `ACTIONS` for the combos.
- The archive draws naturally as a map: each cell a square over the level,
  coloured by how often it was chosen, with the best path to the flag on
  top. `SearchDisplay` draws the trajectories; a level-wide map view is new.
- `scripts/play_goexplore.py` with `--record` (sound) and the 10 s outro.

## Questions to settle when we build it

- The cell: (x/16, y/16) is a common start; add power and area for pipes.
- Cell choice weights (new cells, cells near the frontier of x).
- Exploration: random combos with "repeat the last one 90% of the time",
  as in the paper.

Reference: Ecoffet et al., *First return, then explore* (Nature 2021,
[arXiv 2004.12919](https://arxiv.org/abs/2004.12919)).
