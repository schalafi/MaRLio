# Go-Explore

Go-Explore's first phase clears **World 1-1** and **World 1-3** with no
score, no "go right" hint, no distance guess and no network: only an
archive of the places Mario has reached, savestates to go back to them,
and random buttons.

| Level | Iterations | Cells in the archive | Exploring time (1 core) | Run found (game time) | MCTS / A\* for comparison |
|---|---|---|---|---|---|
| 1-1 | 5,562 | 1,773 | ~2.6 min | 24.8 s | 17.8 s / 19.7 s |
| 1-3 | 3,638 | 1,570 | ~1 min | 19.5 s | 13.8 s / 18.0 s (15 rewinds) |

Recording the video as well takes about 4 and 2.5 minutes.

```bash
uv sync --extra sound
uv run python scripts/play_goexplore.py                                  # 1-1, in a window
uv run python scripts/play_goexplore.py --level 1-3
uv run python scripts/play_goexplore.py --level 1-1 --record videos/goexplore-1-1.mp4 --no-render
uv run python scripts/play_goexplore.py --plan trained/goexplore-1-3.json --clean --record videos/goexplore-1-3-clean.mp4
```

The run is deterministic (`--seed 0`), so these commands give the same
exploration every time. `trained/goexplore-1-1.json` and
`trained/goexplore-1-3.json` are the buttons of the runs found; `--plan`
replays them.

## The idea

Go-Explore (Ecoffet, Huizinga, Lehman, Stanley and Clune, Uber AI, 2019)
was the first method to beat Montezuma's Revenge and Pitfall, games where
random play almost never gets far. The authors saw two reasons why
exploring with random actions fails:

* **Detachment.** An explorer finds something promising, wanders off
  elsewhere, and never comes back to it.
* **Derailment.** Even when it wants to go back, getting there again
  takes the same lucky moves, and random play rarely repeats them: Mario
  dies on the way.

Go-Explore fixes both by **remembering** every kind of place it has
reached, and by **going back** there exactly, with a savestate, before
exploring. "First return, then explore."

### Cells

A *cell* is a coarse summary of the game: here, which 16 x 16 pixel square
of the level Mario is in (one block), which area of the level (bonus rooms
under pipes are other areas) and his power (small, big, fire). Many
moments of the game fall in the same cell; the archive keeps one per
cell, the one reached in the **fewest frames**, with:

* the savestate of that moment, and
* the buttons pressed from the start of the level to get there.

The cell's size decides how fine the map is: too big and the archive can't
tell "on the pipe" from "next to it"; too small and there are so many
cells that exploring them all takes forever.

### One iteration

1. **Choose** a cell, at random, weighted towards cells that were chosen
   rarely, seen rarely, or haven't led anywhere new lately. Each of those
   three counts adds `1 / sqrt(count + 1)` to the weight (the paper's
   count-based weights). New cells weigh most, but every cell keeps a chance.
2. **Go** back to it: load its savestate. Instant and exact.
3. **Explore** from it: 25 random moves (4 frames each, 1.7 s), holding the
   last combo 80% of the time, until Mario dies or the moves run out. The
   combos are the same six as A\* and MCTS, *including running left*.
4. **Update** the archive: every cell the exploration passed through that
   is new, or reached in fewer frames than the archive's way, gets this
   exploration's buttons and savestate.

It stops at the first cell where Mario is sliding down the flagpole. The
buttons stored with that cell are the run.

## What to look for in the video

The video (`--record`) has three parts:

1. **The first 3 iterations at real speed, step by step**: the chosen cell
   outlined in white, "go back to it" (the game jumps to the savestate's
   moment), the random exploration drawn as a yellow line (red if Mario
   dies), and the new cells flashing green.
2. **A time-lapse of the rest** (silent): one picture per iteration at
   first, then fewer and fewer. The level at the top starts black and
   appears only once some exploration has seen it, so it fills in from
   left to right as the archive grows. Squares are cells, brighter the
   more often they were chosen.
3. **The run it found**, from the start, at real speed with sound, and 10
   seconds after the flag.

Things worth pointing out:

* **The archive fills the sky.** Cells cover every height Mario can jump to,
  not only the path: Go-Explore doesn't know what is useful, it only
  knows what is *new*. The bright (much-chosen) cells are at the start
  and wherever the frontier was stuck for a while.
* **Plateaus.** On 1-1 the furthest x stays at 2,466 from iteration
  ~2,400 to ~4,000, at the pit between the staircases. Every cell before
  it keeps being explored, and the gap is jumped once some exploration
  starts from the right cell with the right buttons. Nothing is forgotten
  in the meantime.
* **The run is not elegant.** It is the quickest way the archive happened
  to find, made of random buttons, so Mario hesitates, jumps for nothing
  and sometimes steps back: 24.8 s on 1-1 against MCTS's 17.8 s. MCTS
  looks ahead from every move of the real run; Go-Explore only keeps what
  random play stumbled on. More iterations (`--after-clear N`) keep
  improving the cells near the flag and shorten the run.

## Go-Explore next to A\* and MCTS

| | A\* | MCTS | Go-Explore |
|---|---|---|---|
| Needs a guess of what is good | yes, `h` = distance to the goal | a score at the end of each rollout (x, deaths, flag) | **no**: only "is this place new?" |
| Remembers | the tree of one search | the tree of one search (subtree kept) | **everything**, for the whole level |
| Plays | one move after each search | one move after each search | nothing until the end: the run is read off the archive |
| Dead ends (go left, wait) | hard: `h` says "go right" | hard-ish: rollouts run right | natural: going left is just another new cell |

That last row is why Go-Explore matters: when going right is the wrong
advice (1-2's exit, the mazes of 4-4 and 7-4, Montezuma's Revenge), a
search guided by distance gets stuck, while an archive of "places I've
been" keeps growing.

## Code

* `explorer.py`: `Cell`, `GoExplore` (`choose`, `iterate`, `run`,
  `result`). The run is a `PlayResult`, the same plan format as A\* and
  MCTS, so `astar.agent.replay` replays it.
* `display.py`: `ExploreDisplay`, the video frame (level overview that
  fills in, the game, the zoomed archive, the growth chart) and
  `map_image`, the archive over the whole level (`--map`, next to the
  video by default).
* `scripts/play_goexplore.py`: the command line.

Options worth trying: `--cell-size 8` or `32`, `--explore-moves`,
`--repeat 0` (buttons that change every move: Mario mostly jitters),
`--seed`, `--after-clear 2000`.

## Phase 2: robustify (not built yet)

Phase 1 uses savestates, which only a search can use: a real player has
to start from the beginning every time. Phase 2 trains a network to play
the run without savestates. The paper used the *backward algorithm*
(Salimans and Chen 2018): train with PPO starting near the end of the
found run, then start further and further back, until the network plays
the whole level from the start. Imitation learning on the found runs is a
cheaper first try. That's what turns the search into learning, and it is
the natural next step after this one.

Reference: Ecoffet et al., *First return, then explore* (Nature 2021,
[arXiv 2004.12919](https://arxiv.org/abs/2004.12919)); the first version,
*Go-Explore: a New Approach for Hard-Exploration Problems*
([arXiv 1901.10995](https://arxiv.org/abs/1901.10995)).
