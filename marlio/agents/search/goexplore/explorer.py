"""Go-Explore, phase 1: an archive of cells, go back to one, explore from it.

Go-Explore (Ecoffet et al. 2019-2021) remembers every *kind of place* it has
reached and how it got there. The places are **cells**: coarse summaries of
the game, here Mario's position in 16 x 16 pixel squares, the level area he
is in (the bonus rooms are other areas) and his power (small, big, fire).
For every cell the **archive** keeps the quickest way found to it: the
buttons pressed from the start of the level and a savestate of the moment
it got there.

Then it repeats one *iteration*:

1. **Choose** a cell from the archive, preferring cells that were chosen or
   seen rarely (they are probably at the edge of what has been explored).
2. **Go** back to it: load its savestate. No need to play back to it,
   and no luck needed to get there again: it is instant and exact.
3. **Explore** from it: press random buttons for ``explore_moves`` moves
   (4 frames each), repeating the last combo most of the time, until Mario
   dies or the moves run out.
4. **Update** the archive: every cell reached that is new, or reached in
   fewer frames than before, gets this way to it and the savestate.

There is no "go right" anywhere: no score, no distance, no network. Mario
gets to the flag only because the archive keeps every stepping stone and
the least-visited ones get explored most. That's what makes it good at
dead ends (a random explorer that has to start from the beginning every
time almost never gets past a hard spot twice).

``GoExplore.run`` stops at the first cell where Mario clears the level
(or after ``after_clear`` more iterations, to look for a quicker way).
The buttons to that cell are a ``PlayResult`` plan, replayable like A*'s
and MCTS's.

Phase 2, *robustify* (training a network to repeat the run without
savestates), is not built yet; see README.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from marlio.agents.search.actions import ACTIONS, FRAMES_PER_ACTION
from marlio.agents.search.astar.agent import PlayResult
from marlio.agents.search.game import _AREA, Game, MarioInfo

CellKey = tuple[int, int, int, int]     # (area, x // size, y // size, power)


@dataclass
class Cell:
    """One place in the archive and the quickest way found to it."""

    key: CellKey
    state: bytes                     # the savestate when Mario first (fastest) got here
    actions: list[int]               # the buttons from the start of the level to here
    frames: int                      # frames played to get here (len(actions) * 4)
    info: MarioInfo                  # Mario when he got here
    found: int                       # the iteration it was found (or last improved)
    chosen: int = 0                  # times chosen to explore from
    seen: int = 0                    # times an exploration passed through it
    since_new: int = 0               # times chosen since it last led to a new or better cell
    cleared: bool = False            # Mario reaches the flag here

    @property
    def area(self) -> int:
        return self.key[0]


@dataclass
class Iteration:
    """What one iteration did, for showing it."""

    number: int
    start: Cell                      # the cell chosen
    path: list[MarioInfo] = field(default_factory=list)  # Mario after every frame explored
    new: list[Cell] = field(default_factory=list)        # cells found for the first time
    better: list[Cell] = field(default_factory=list)     # cells reached faster than before
    died: bool = False
    cleared: Cell | None = None


# Called with the game after every frame explored (to show the exploration
# as it happens) and once per iteration with what it did.
OnExploreFrame = Callable[[Game, MarioInfo, Iteration], None]
OnIteration = Callable[[Iteration], None]


class GoExplore:
    """Go-Explore's exploration phase on one level.

    ``cell_size``: pixels per cell side (16: a block). ``explore_moves``:
    random moves per exploration (25 moves = 100 frames, 1.7 s).
    ``repeat``: chance of holding the previous combo for another move
    (random buttons that change every move only make Mario jitter;
    holding them makes runs and long jumps). ``seed``: the run is
    deterministic for a given seed.
    """

    def __init__(self, game: Game, cell_size: int = 16, explore_moves: int = 25, repeat: float = 0.8,
                 seed: int = 0, actions=ACTIONS, frames: int = FRAMES_PER_ACTION,
                 max_frames: int = 400 * 24):
        self.game = game
        self.cell_size = cell_size
        self.explore_moves = explore_moves
        self.repeat = repeat
        self.actions = [byte for _, byte in actions]
        self.frames = frames
        self.max_frames = max_frames
        self.rng = np.random.default_rng(seed)
        self.archive: dict[CellKey, Cell] = {}
        self.iterations = 0
        self.frames_played = 0
        self.history: list[tuple[int, int, int]] = []   # (iteration, cells, best x) after each iteration
        self.best_cleared: Cell | None = None
        game.load(game.start)
        start = self._key(game.info(), game)
        self.start = Cell(start, game.start, [], 0, game.info(), 0)
        self.archive[start] = self.start

    # -- cells ------------------------------------------------------------
    def _key(self, info: MarioInfo, game: Game) -> CellKey:
        area = int(game.ram[_AREA])
        return area, info.x // self.cell_size, min(info.y, 239) // self.cell_size, info.power

    def weight(self, cell: Cell) -> float:
        """How much to prefer exploring from ``cell`` (the paper's count-based weights).

        Each count adds 1 / sqrt(count + 1): cells chosen, seen or
        fruitless rarely weigh most, and the weight never drops to zero, so
        every cell keeps some chance. A cleared cell is never chosen.
        """
        if cell.cleared:
            return 0.0
        return (1 / math.sqrt(cell.chosen + 1) + 1 / math.sqrt(cell.seen + 1)
                + 1 / math.sqrt(cell.since_new + 1))

    def choose(self) -> Cell:
        cells = list(self.archive.values())
        weights = np.array([self.weight(cell) for cell in cells])
        return cells[self.rng.choice(len(cells), p=weights / weights.sum())]

    @property
    def best_x(self) -> int:
        return max(cell.info.x for cell in self.archive.values() if cell.area == self.start.area)

    # -- one iteration ------------------------------------------------------
    def iterate(self, on_frame: OnExploreFrame | None = None,
                on_go: Callable[[Game, Iteration], None] | None = None) -> Iteration:
        """Choose a cell, go back to it, explore from it, update the archive.

        ``on_go(game, iteration)`` is called just after the savestate is
        loaded (it may play frames, if it loads the state again).
        """
        self.iterations += 1
        cell = self.choose()
        cell.chosen += 1
        it = Iteration(self.iterations, cell)
        game = self.game
        game.load(cell.state)                       # "go": instant, exact
        if on_go is not None:
            on_go(game, it)
            game.load(cell.state)
        actions = list(cell.actions)
        frames = cell.frames
        action = int(self.rng.choice(self.actions))
        seen_here: set[CellKey] = {cell.key}
        for _ in range(self.explore_moves):
            if self.rng.random() >= self.repeat:
                action = int(self.rng.choice(self.actions))
            actions.append(action)
            info = None
            for _ in range(self.frames):
                game.frame(action)
                frames += 1
                info = game.info()
                it.path.append(info)
                if on_frame is not None:
                    on_frame(game, info, it)
                if info.dead or info.cleared:
                    break
            self.frames_played += self.frames
            if info.dead or frames >= self.max_frames:
                it.died = True
                break
            key = self._key(info, game)
            if key not in seen_here:
                seen_here.add(key)
                self._visit(key, game, info, actions, frames, it)
            if info.cleared:
                break
        if it.new or it.better:
            cell.since_new = 0
        else:
            cell.since_new += 1
        self.history.append((self.iterations, len(self.archive), self.best_x))
        return it

    def _visit(self, key: CellKey, game: Game, info: MarioInfo, actions: list[int], frames: int,
               it: Iteration) -> None:
        old = self.archive.get(key)
        if old is not None:
            old.seen += 1
            if frames >= old.frames:
                return
        cell = Cell(key, game.save(), list(actions), frames, info, self.iterations, cleared=info.cleared)
        if old is None:
            it.new.append(cell)
        else:
            cell.chosen, cell.seen = old.chosen, old.seen
            it.better.append(cell)
        self.archive[key] = cell
        if info.cleared and (self.best_cleared is None or frames < self.best_cleared.frames):
            self.best_cleared = cell
            it.cleared = cell

    # -- a whole run ----------------------------------------------------------
    def run(self, max_iterations: int = 100_000, after_clear: int = 0,
            on_iteration: OnIteration | None = None, on_frame: OnExploreFrame | None = None,
            on_go: Callable[[Game, Iteration], None] | None = None) -> PlayResult:
        """Iterate until a cell clears the level (then ``after_clear`` more iterations)."""
        cleared_at = None
        while self.iterations < max_iterations:
            it = self.iterate(on_frame, on_go)
            if on_iteration is not None:
                on_iteration(it)
            if self.best_cleared is not None and cleared_at is None:
                cleared_at = self.iterations
            if cleared_at is not None and self.iterations - cleared_at >= after_clear:
                break
        return self.result()

    def result(self) -> PlayResult:
        """The quickest way to the flag found so far (or to the furthest cell)."""
        best = self.best_cleared or max((c for c in self.archive.values() if c.area == self.start.area),
                                        key=lambda c: (c.info.x, -c.frames))
        return PlayResult(self.game.world, self.game.stage, self.frames, list(best.actions), best.frames,
                          best.info.x, cleared=best.cleared, nodes=self.iterations, algorithm="goexplore")
