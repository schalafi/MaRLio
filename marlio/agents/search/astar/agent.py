"""Playing a whole level with the A* planner, and replaying what it found.

``play_level`` alternates search and play: search from the current moment,
play the first combo of the best path for real, repeat until the flag (or
death, or the clock runs out). Every combo played is kept, so the run can
be saved as a *plan* (a list of controller bytes) and replayed later
without searching: the emulator is deterministic, so the same buttons from
the same start always give the same run.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from marlio.agents.search.astar.planner import AStarPlanner, SearchResult, explore_cell
from marlio.agents.search.game import Game, MarioInfo

# Called after every frame played for real, with the search that chose it
# (None when replaying a saved plan).
OnFrame = Callable[[Game, MarioInfo, "SearchResult | None"], None]


@dataclass
class PlayResult:
    world: int
    stage: int
    frames_per_action: int
    actions: list[int] = field(default_factory=list)
    frames: int = 0
    x: int = 0
    cleared: bool = False
    died: bool = False
    nodes: int = 0                   # nodes made by all the searches together

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "algorithm": "astar", "world": self.world, "stage": self.stage,
            "frames_per_action": self.frames_per_action, "frames": self.frames, "x": self.x,
            "cleared": self.cleared, "died": self.died, "nodes": self.nodes, "actions": self.actions,
        }) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> PlayResult:
        data = json.loads(Path(path).read_text())
        return cls(data["world"], data["stage"], data["frames_per_action"], data["actions"],
                   data["frames"], data["x"], data["cleared"], data["died"], data.get("nodes", 0))


def _play(game: Game, action: int, frames: int, result: PlayResult, search: SearchResult | None,
          on_frame: OnFrame | None) -> bool:
    """Play one combo for real; True when the run is over."""
    for _ in range(frames):
        game.frame(action)
        info = game.info()
        result.frames += 1
        result.x = max(result.x, info.x)
        result.cleared |= bool(info.cleared)
        result.died |= bool(info.dead)
        if on_frame is not None:
            on_frame(game, info, search)
        if info.cleared or info.dead:
            return True
    return False


def play_level(planner: AStarPlanner, commit: int = 1, max_frames: int = 400 * 24, reuse_plan: bool = True,
               on_frame: OnFrame | None = None, on_search: Callable[[SearchResult], None] | None = None,
               stuck_moves: int = 60) -> PlayResult:
    """Play the planner's level from the start, searching before every move.

    ``commit``: how many combos of each plan to play before searching
    again (1 re-plans every 4 frames). ``max_frames``: give up after this
    many frames (default: the level's 400-tick clock, 24 frames per tick).
    ``reuse_plan``: start each search by trying what is left of the
    previous plan (much faster). Off, every search starts from nothing,
    which shows A* at work better. ``stuck_moves``: after this many moves
    without getting further right (and no way to the goal), head for the
    least-visited spot the search reached and play its whole path, to get
    out of dead ends (0: never).
    """
    game = planner.game
    game.load(game.start)
    result = PlayResult(game.world, game.stage, planner.frames)
    plan: list[int] = []
    visits: dict[tuple[int, int], int] = {}
    best_x, since_best = -1, 0

    def count(game, info, search):
        visits[explore_cell(info)] = visits.get(explore_cell(info), 0) + 1
        if on_frame is not None:
            on_frame(game, info, search)

    while result.frames < max_frames:
        now = game.save()
        search = planner.search(now, seed=plan if reuse_plan else None)
        result.nodes += len(search.nodes)
        if on_search is not None:
            on_search(search)
        moves = commit
        x = game.info().x
        if x > best_x or game.info().piping:
            best_x, since_best = x, 0
        else:
            since_best += 1
        plan = search.plan() or [0]     # no move survives: let go and hope
        if stuck_moves and since_best >= stuck_moves and not search.reached_goal:
            target = planner.explore(search, visits)
            if target is not None:
                search.best = target
                plan = search.plan()
                moves = len(plan)       # go all the way there before searching again
        game.load(now)
        for action in plan[:moves]:
            result.actions.append(action)
            if _play(game, action, planner.frames, result, search, count):
                return result
        plan = plan[moves:]             # the next search tries the rest first
    return result


def replay(game: Game, plan: PlayResult, on_frame: OnFrame | None = None) -> PlayResult:
    """Play a saved plan's buttons again from the start of its level."""
    game.load(game.start)
    result = PlayResult(plan.world, plan.stage, plan.frames_per_action)
    for action in plan.actions:
        result.actions.append(action)
        if _play(game, action, plan.frames_per_action, result, None, on_frame):
            break
    return result
