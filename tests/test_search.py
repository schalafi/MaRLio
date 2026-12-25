"""The search algorithms' savestate game, A* planner, replay and drawing."""

import gc
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_retro")

from marlio.agents.search.astar.agent import PlayResult, replay  # noqa: E402
from marlio.agents.search.astar.planner import AStarPlanner  # noqa: E402
from marlio.agents.search.display import LevelMap, PartialTree, SearchDisplay, tree_layout  # noqa: E402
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


def test_display_draws_game_tree_and_difficulty_strip(game):
    game.load(game.start)
    tree = AStarPlanner(game, budget=200).search()
    display = SearchDisplay(scale=2, budget=200)
    frame = display.draw(game.screen(), game.info().screen_left, tree, ["A*"])
    assert frame.shape == (display.size[1], display.size[0], 3)
    assert display.history == [(len(tree.nodes) - 1, tree.reached_goal)]
    display.draw(game.screen(), 0, tree)  # same tree, same move: counted once
    display.draw(game.screen(), 0, PartialTree(tree.nodes[:5], tree.goal_x))  # an --explain step: not a move
    assert len(display.history) == 1


def test_tree_layout_puts_parents_between_their_children(game):
    game.load(game.start)
    tree = AStarPlanner(game, budget=200).search()
    rows = tree_layout(tree.nodes)
    kept = [node for node in tree.nodes if node.status != "duplicate"]
    assert len(rows) == len(kept)
    for node in kept[1:]:
        assert rows[id(node)][0] == rows[id(node.parent)][0] + 1


def test_level_map_draws_the_level_with_the_searches(game):
    game.load(game.start)
    level_map = LevelMap(budget=200)
    level_map.add_frame(game.screen(), game.info().screen_left)
    level_map.add_search(AStarPlanner(game, budget=200).search())
    image = level_map.image()
    assert image.width >= 2 * 240 and level_map.counts


def test_strategies_agree_on_the_moment_but_not_the_effort(game):
    """A* finds the shortest plan the uninformed searches would find, growing fewer nodes."""
    from marlio.agents.search.compare import STRATEGIES, results_table, run_strategies

    game.load(game.start)
    game.step(RUN_RIGHT, 100)  # just before the first goomba
    runs = {run.strategy.key: run for run in run_strategies(game, game.save(), budget=3000)}
    astar, bfs = runs["astar"], runs["bfs"]
    assert astar.found and runs["wastar"].found and runs["greedy"].found
    if bfs.found:  # if breadth-first gets there, A* matches its plan length with less work
        assert astar.plan_frames == bfs.plan_frames and astar.result.expanded < bfs.result.expanded
    assert runs["greedy"].plan_frames >= astar.plan_frames
    assert len(results_table(list(runs.values())).splitlines()) == 2 + len(STRATEGIES)


def test_frontier_replay_matches_the_search_and_draws(game):
    """The animation's queue pops nodes in the order A* grew them, and f in pixels is 3x the planner's."""
    from marlio.agents.search.frontier import FrontierAnimation, expansions

    game.load(game.start)
    game.step(RUN_RIGHT, 100)
    result = AStarPlanner(game, weight=2.0).search()
    steps = expansions(result)
    assert len(steps) == result.expanded
    assert [step.node.expanded_at for step in steps] == list(range(result.expanded))
    for step in steps:
        assert step.node not in step.after and step.before[0] is step.node
    anim = FrontierAnimation(result, game.screen(), result.root.info.screen_left, 2.0, "test", size=(960, 540))
    for node in result.nodes:
        if not node.info.cleared:
            assert anim.f(node) == round(3 * node.f)
    frame = anim.frame(0, "child", 3, narration="hello")
    assert frame.shape == (540, 960, 3)
    assert anim.frame(len(steps) - 1, "push", plan=True).shape == (540, 960, 3)


def test_futures_explainer_cuts_out_mario_and_scores_in_seconds(game):
    """Ghosts are Mario's own pixels; f = g + h in seconds; the best future is the one A* explored next."""
    from marlio.agents.search.futures import FuturesExplainer, mario_sprite

    game.load(game.start)
    game.step(RUN_RIGHT, 100)
    root_screen = game.screen()
    info = game.info()
    sprite = mario_sprite(root_screen, info.x, info.y, info.screen_left)
    assert 40 < (np.asarray(sprite)[:, :, 3] > 0).sum() < 300   # small Mario's pixels, not the sky
    result = AStarPlanner(game, weight=1.0, frames_per_action=30, horizon=200).search()
    ex = FuturesExplainer(game, result, root_screen, 30, "test", size=(960, 540))
    for node in result.nodes[1:]:
        score = ex.score(node)
        assert abs(score.f - node.f / 60) < 1e-6
    for k in range(len(ex.steps) - 1):
        best = ex.best_child(k)
        if ex.steps[k + 1].node in ex.steps[k].children:
            assert best is ex.steps[k + 1].node
    assert ex.frame(0, shown=3, grow=0.5, caption="hi").shape == (540, 960, 3)


def test_mcts_tree_counts_visits_and_avoids_the_first_goomba(game):
    from marlio.agents.search.mcts.planner import MCTSPlanner

    game.load(game.start)
    for _ in range(14):                 # run right until the first Goomba is close (x 168)
        game.step(RUN_RIGHT, 4)
    planner = MCTSPlanner(game, simulations=60, horizon=16, seed=1, graft=False)
    result = planner.search()
    root = result.root
    assert root.visits == 60
    assert sum(kid.visits for kid in root.children) == 60   # every simulation adds one node below the root
    assert result.nodes[0] is root and len(result.nodes) == 61
    assert all(node.depth == len(node.path()) for node in result.nodes)
    # The move MCTS plays doesn't die right away, and the tree is drawable.
    action = planner.move(result)
    child = next(kid for kid in root.children if kid.action == action)
    assert child.status != "dead"
    frame = SearchDisplay(scale=1, title="MCTS", budget=200).draw(game.screen(), game.info().screen_left, result)
    assert frame.shape == (224 + 50, 240 + 180, 3)
    # Grafting keeps record-breaking rollouts as branches: a deeper tree.
    grafted = MCTSPlanner(game, simulations=60, horizon=16, seed=1).search(result.root.state)
    assert len(grafted.nodes) > 61
    assert max(node.depth for node in grafted.nodes) > max(node.depth for node in result.nodes)


def test_mcts_keeps_the_subtree_of_the_move_played(game):
    from marlio.agents.search.mcts.planner import MCTSPlanner

    game.load(game.start)
    planner = MCTSPlanner(game, simulations=30, horizon=12, seed=0)
    result = planner.search()
    action = planner.move(result)
    kept = next(kid for kid in result.root.children if kid.action == action)
    game.load(result.root.state)
    game.step(action, planner.frames)
    planner.advance(action, game.save())
    assert planner.root is kept and kept.parent is None and kept.depth == 0
    again = planner.search()
    assert again.root is kept and again.root.visits == kept.visits >= 30


def test_saved_mcts_runs_replay(game):
    for level in ("1-1", "1-3"):
        path = Path(__file__).parent.parent / "trained" / f"mcts-{level}.json"
        if not path.exists():
            continue
        plan = PlayResult.load(path)
        assert plan.algorithm == "mcts"
        if (plan.world, plan.stage) == (game.world, game.stage):
            assert replay(game, plan).cleared


def test_goexplore_grows_its_archive_and_keeps_the_quickest_way(game):
    from marlio.agents.search.goexplore.display import ExploreDisplay
    from marlio.agents.search.goexplore.explorer import GoExplore

    explorer = GoExplore(game, seed=0)
    display = ExploreDisplay(explorer)
    for _ in range(40):
        it = explorer.iterate(on_frame=lambda game, info, it: display.see(game, info))
    assert len(explorer.archive) > 30 and explorer.best_x > 200
    # Every cell's savestate is where its buttons lead: replaying them from the start lands in the cell.
    cell = max(explorer.archive.values(), key=lambda c: c.info.x)
    game.load(game.start)
    for action in cell.actions:
        game.step(action, explorer.frames)
    assert explorer._key(game.info(), game) == cell.key
    frame = display.draw(game.screen(), it)
    assert frame.shape == (736, 1280, 3)


def test_saved_goexplore_runs_replay(game):
    for level in ("1-1", "1-3"):
        path = Path(__file__).parent.parent / "trained" / f"goexplore-{level}.json"
        if not path.exists():
            continue
        plan = PlayResult.load(path)
        assert plan.algorithm == "goexplore"
        if (plan.world, plan.stage) == (game.world, game.stage):
            assert replay(game, plan).cleared
