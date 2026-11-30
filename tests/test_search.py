"""The search algorithms' savestate game, A* planner, replay and drawing."""

import gc
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_retro")

from marlio.agents.search.astar.agent import PlayResult, replay  # noqa: E402
from marlio.agents.search.astar.planner import AStarPlanner  # noqa: E402
from marlio.agents.search.display import SearchDisplay  # noqa: E402
from marlio.agents.search.game import Game, area_for  # noqa: E402

RUN_RIGHT = 0x80 | 0x02
TRAINED = Path(__file__).parent.parent / "trained" / "astar-1-1.json"


@pytest.fixture(scope="module")
def game():
    # stable-retro allows one emulator per process: share it, and free it after.
    game = Game(1, 1)
    yield game
    game.close()
    gc.collect()


def test_area_for_matches_gym_super_mario_bros():
    assert area_for(1, 1) == 1
    assert area_for(1, 2) == 3  # 1-2 starts after the short walk-in area
    assert area_for(3, 2) == 2


def test_game_starts_where_gym_super_mario_bros_does(game):
    game.load(game.start)
    info = game.info()
    assert (info.x, info.y, info.dead, info.cleared) == (40, 176, False, False)
    assert game.screen().shape == (224, 240, 3)


def test_savestates_replay_exactly(game):
    game.load(game.start)
    first = [(i.x, i.y) for i in game.step(RUN_RIGHT, 90)]
    game.load(game.start)
    again = [(i.x, i.y) for i in game.step(RUN_RIGHT, 90)]
    assert first == again and first[-1][0] > 150


def test_running_into_the_first_goomba_dies(game):
    game.load(game.start)
    assert any(info.dead for info in game.step(RUN_RIGHT, 400))


def test_astar_finds_a_path_past_the_first_goomba(game):
    game.load(game.start)
    game.step(RUN_RIGHT, 100)  # close to the goomba
    result = AStarPlanner(game).search()
    assert result.reached_goal
    plan = result.plan()
    game.load(result.root.state)
    infos = [info for action in plan for info in game.step(action, 4)]
    assert not any(info.dead for info in infos)
    assert infos[-1].x >= result.goal_x


def test_saved_astar_run_clears_1_1(game):
    plan = PlayResult.load(TRAINED)
    assert plan.cleared
    result = replay(game, plan)
    assert result.cleared and result.frames == plan.frames
    assert json.loads(TRAINED.read_text())["algorithm"] == "astar"


def test_display_draws_the_tree_over_an_enlarged_screen(game):
    game.load(game.start)
    tree = AStarPlanner(game, budget=200).search()
    frame = SearchDisplay(scale=2).draw(game.screen(), game.info().screen_left, tree, ["A*"])
    assert frame.shape == (448, 480, 3)
    plain = SearchDisplay(scale=2).draw(game.screen(), 0)
    assert not np.array_equal(frame, plain)
