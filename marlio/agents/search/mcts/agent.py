"""Playing a whole level with the MCTS planner.

``play_level`` alternates search and play, as A* does: run the
simulations from the current moment, play the most-visited move for real,
keep that move's subtree, repeat. The buttons played are saved as a
``PlayResult`` plan, so ``astar.agent.replay`` (which only replays
buttons) shows the run again without searching.

``rewind`` is the same whole-level backtracking A* uses on 1-3: when Mario
dies, go back a few moves, forbid the move played there, and search again.
"""

from __future__ import annotations

from collections.abc import Callable

from marlio.agents.search.astar.agent import OnFrame, PlayResult, _play
from marlio.agents.search.mcts.planner import MCTSPlanner, SearchResult


def play_level(planner: MCTSPlanner, max_frames: int = 400 * 24, on_frame: OnFrame | None = None,
               on_search: Callable[[SearchResult], None] | None = None, rewind: int = 0,
               rewind_moves: int = 10, on_rewind: Callable[[object, int], None] | None = None,
               reuse_tree: bool = True) -> PlayResult:
    """Play the planner's level from the start, searching before every move.

    ``reuse_tree``: keep the subtree under the move played (default), so
    each search starts with the simulations of the last. ``rewind``: on
    death, go back ``rewind_moves`` moves (5 more each time Mario dies near
    the same spot), forbid the move played there, and search again, up to
    this many times (0: never).
    """
    game = planner.game
    game.load(game.start)
    planner.reset()
    result = PlayResult(game.world, game.stage, planner.frames, algorithm="mcts")
    checkpoints: list[tuple[bytes, int, int, int]] = []
    banned: dict[int, set[int]] = {}
    deaths_near: dict[int, int] = {}
    rewinds_left = rewind

    while result.frames < max_frames:
        now = game.save()
        here = len(result.actions)
        checkpoints.append((now, here, result.frames, result.x))
        search = planner.search(now, banned=banned.get(here, set()))
        result.nodes += search.simulations
        if on_search is not None:
            on_search(search)
        action = planner.move(search)
        game.load(now)
        result.actions.append(action)
        over = _play(game, action, planner.frames, result, search, on_frame)
        if not over:
            if reuse_tree:
                planner.advance(action, game.save())
            else:
                planner.reset()
            continue
        if result.cleared or not rewinds_left:
            return result
        # Mario died: rewind.
        rewinds_left -= 1
        result.rewinds += 1
        spot = game.info().x // 64
        deaths_near[spot] = deaths_near.get(spot, 0) + 1
        back = rewind_moves + 5 * (deaths_near[spot] - 1)
        decision = max(0, len(checkpoints) - 1 - back)
        state, here, frames, x = checkpoints[decision]
        del checkpoints[decision:]
        banned.setdefault(here, set()).add(result.actions[here])
        if len(banned[here]) >= len(planner.actions):
            banned[here].clear()
        del result.actions[here:]
        result.frames, result.x, result.died = frames, x, False
        if on_rewind is not None:
            on_rewind(game, back)
        game.load(state)
        planner.reset()
    return result
