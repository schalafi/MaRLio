"""AlphaZero step 1-2: the network's inputs, the network, and MCTS guided by it."""

import gc
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_retro")

from marlio.agents.alphazero import features  # noqa: E402
from marlio.agents.alphazero.network import PolicyValueNet, load_net  # noqa: E402
from marlio.agents.search.game import Game  # noqa: E402
from marlio.inputs import input_grid, mario_position  # noqa: E402

RUN_RIGHT, RUN_JUMP = 0x82, 0x83


@pytest.fixture(scope="module")
def game():
    game = Game(1, 1)
    yield game
    game.close()
    gc.collect()


def test_grid_from_the_search_emulator_matches_nes_py(game):
    """The search's emulator (stable-retro) and nes-py give the same grid when Mario is at the same spot."""
    from marlio.env import make_marios_env

    game.load(game.start)
    retro = []
    for t in range(150):
        game.frame(RUN_JUMP if (t // 15) % 2 == 0 else RUN_RIGHT)
        retro.append((mario_position(game.ram), input_grid(game.ram)))
    env = make_marios_env()
    env.reset()
    nes = {}
    for t in range(160):
        jump = (t // 15) % 2 == 0
        *_, terminated, truncated, _ = env.step(np.array([int(jump), 1, 0, 0, 0, 1]))
        ram = env.unwrapped.ram
        nes[mario_position(ram)] = input_grid(ram)
        if terminated or truncated:
            break
    env.close()
    matched = [(grid, nes[pos]) for pos, grid in retro if pos in nes]
    assert len(matched) > 50
    assert all((a == b).all() for a, b in matched)


def test_features_stack_four_grids_and_read_mario(game):
    game.load(game.start)
    history = features.push(None, game.ram)
    assert len(history) == features.FRAMES_STACKED
    x = features.encode(history, game.ram)
    assert x.shape == (features.SIZE,) and x.dtype == np.float32
    numbers = dict(zip(features.NUMBER_NAMES, x[-len(features.NUMBER_NAMES):]))
    assert numbers["on_ground"] == 1 and numbers["small"] == 1 and numbers["a_held"] == 0
    for _ in range(30):
        game.frame(RUN_RIGHT)
    for _ in range(4):
        game.frame(RUN_JUMP)
    history = features.push(history, game.ram)
    numbers = dict(zip(features.NUMBER_NAMES, features.numbers(game.ram)))
    assert numbers["x_speed"] > 0.5 and numbers["y_speed"] < 0
    assert numbers["on_ground"] == 0 and numbers["a_held"] == 1 and numbers["b_held"] == 1
    # The newest grid is last; the older ones moved up one place.
    assert history[-1] is not history[0]
    assert "x_speed" in features.describe(features.encode(history, game.ram))


def test_untrained_network_is_uniform_and_saves(tmp_path):
    net = PolicyValueNet(seed=3)
    assert 200_000 < net.weight_count < 230_000
    x = np.random.default_rng(0).standard_normal(features.SIZE).astype(np.float32)
    policy, value = net.predict(x)
    assert policy.shape == (len(net.actions),)
    assert np.allclose(policy, 1 / len(net.actions)) and value == 0
    # Give the heads some weights, save, load: same answers.
    rng = np.random.default_rng(1)
    net.policy_head = (rng.standard_normal(net.policy_head[0].shape).astype(np.float32), net.policy_head[1])
    net.value_head = (rng.standard_normal(net.value_head[0].shape).astype(np.float32), net.value_head[1])
    path = tmp_path / "net.json"
    net.save(path)
    again = load_net(str(path))
    p1, v1 = net.predict(x)
    p2, v2 = again.predict(x)
    assert np.allclose(p1, p2) and np.isclose(v1, v2) and abs(p1.sum() - 1) < 1e-5


def test_network_guided_mcts_searches_and_plays(game):
    from marlio.agents.search.mcts.planner import MCTSPlanner

    game.load(game.start)
    for _ in range(40):
        game.frame(RUN_RIGHT)
    state = game.save()
    planner = MCTSPlanner(game, simulations=40, horizon=12, net=PolicyValueNet())
    result = planner.search(state)
    assert result.root.prior is not None and result.root.history is not None
    assert sum(kid.visits for kid in result.root.children) == 40
    # PUCT can go deep before trying every combo; every node it grew has a policy.
    assert max(node.depth for node in result.nodes) > 2
    assert all(node.prior is not None for node in result.nodes if not node.terminal)
    assert result.rollout_frames == 0            # value only: no rollouts
    target = result.visit_policy(planner.actions)
    assert target.shape == (6,) and abs(target.sum() - 1) < 1e-6
    assert planner.move(result) in planner.actions

    # Half rollouts, half value: rollouts are played again.
    mixed = MCTSPlanner(game, simulations=20, horizon=12, net=PolicyValueNet(), rollout_mix=0.5)
    assert mixed.search(state).rollout_frames > 0

    # No simulations: the network alone picks (an untrained one: the first combo).
    alone = MCTSPlanner(game, simulations=0, net=PolicyValueNet())
    assert alone.move(alone.search(state)) == planner.actions[0]


def test_plain_mcts_is_unchanged_without_a_network(game):
    """Same seed, no network: the same tree as before this change (no priors, rollouts played)."""
    from marlio.agents.search.mcts.planner import MCTSPlanner

    game.load(game.start)
    result = MCTSPlanner(game, simulations=30, horizon=12, seed=0).search(game.start)
    assert result.rollout_frames > 0
    assert all(node.prior is None and node.history is None for node in result.nodes)


def test_value_targets_discount_the_progress_that_followed():
    from marlio.agents.alphazero.data import value_targets

    v = value_targets(np.array([10.0, 10.0, -400.0]), discount=0.5, horizon=2)
    assert np.allclose(v, [15.0, -190.0, -400.0])


def test_training_gradients_match_finite_differences():
    """Backpropagation gives the same slopes as nudging a weight and watching the loss."""
    from marlio.agents.alphazero.train import _params, evaluate, train_step

    rng = np.random.default_rng(0)
    net = PolicyValueNet(inputs=10, hidden=(8, 6))
    for head in (net.policy_head, net.value_head):
        head[0][...] = rng.standard_normal(head[0].shape) * 0.3
    x = rng.standard_normal((5, 10)).astype(np.float32)
    p = rng.dirichlet(np.ones(6), 5).astype(np.float32)
    v = (rng.standard_normal(5) * 100).astype(np.float32)
    params = _params(net)
    state = {"t": 0, "m": [np.zeros_like(q) for q in params], "s": [np.zeros_like(q) for q in params]}
    train_step(net, x, p, v, state, lr=0.0, weight_decay=0.0, value_weight=1.0)
    gradients = [m / 0.1 for m in state["m"]]          # Adam's first average is 0.1 x the gradient
    for param, gradient in zip(params, gradients):
        index = tuple(rng.integers(0, size) for size in param.shape)
        old = param[index]
        param[index] = old + 1e-2
        up = evaluate(net, x, p, v).total
        param[index] = old - 1e-2
        down = evaluate(net, x, p, v).total
        param[index] = old
        assert abs((up - down) / 2e-2 - gradient[index]) < 0.05 + 0.02 * abs(gradient[index])


def test_training_learns_a_simple_rule():
    """A network trained on 'jump when an enemy is right ahead' gets it right on samples it never saw."""
    from marlio.agents.alphazero.train import train

    rng = np.random.default_rng(1)
    n = 2000
    # Random blocks here and there, so every sample looks different.
    x = (rng.random((n, features.SIZE)) < 0.1).astype(np.float32)
    ahead = rng.random(n) < 0.5
    newest = (features.FRAMES_STACKED - 1) * features.GRID_CELLS
    x[:, newest + 6 * 13 + 7] = 0
    x[ahead, newest + 6 * 13 + 7] = -1            # enemy in the cell right of Mario
    policy = np.zeros((n, 6), np.float32)
    policy[ahead, 1] = 1                           # run right + jump
    policy[~ahead, 0] = 1                          # run right
    value = np.where(ahead, 50.0, 300.0).astype(np.float32)
    data = {"x": x, "policy": policy, "value": value, "mario_x": np.zeros(n, np.int32),
            "group": np.arange(n, dtype=np.int32) // 200}
    net = PolicyValueNet(seed=0)
    rows = train(net, data, epochs=30, log=lambda *_: None)
    assert rows[-1]["val_agree"] > 0.9
    assert rows[-1]["val_value_error_px"] < 60


def test_collect_and_evaluate_scripts_run(tmp_path):
    """A tiny run of the collector and the evaluation, each in a fresh process.

    stable-retro allows one emulator per process (this module's fixture holds
    one), so the scripts run in their own Python, as their worker pools do.
    """
    import json
    import subprocess
    import sys

    root = Path(__file__).parent.parent

    def call(module, function, job):
        code = (f"import json, sys; sys.path.insert(0, 'scripts'); import {module}; "
                f"print(json.dumps({module}.{function}(json.loads(sys.argv[1]))))")
        out = subprocess.run([sys.executable, "-c", code, json.dumps(job)], cwd=root, check=True,
                             capture_output=True, text=True).stdout
        return json.loads(out.strip().splitlines()[-1])

    index, count, ended, _ = call("collect_mcts_data", "play_stretch", {
        "index": 0, "level": "1-1", "seed": 2, "moves": 6, "simulations": 4, "from_start": 0.0,
        "path": str(tmp_path / "s.npz")})
    with np.load(tmp_path / "s.npz") as data:
        assert data["x"].shape[1] == features.SIZE and len(data["x"]) == count
    row = call("eval_net", "run_one", {"net": "untrained", "level": "1-1", "simulations": 0, "run": 0,
                                       "delay": 9, "stuck": 150, "max_moves": 5,
                                       "plan": str(tmp_path / "p.json")})
    assert row["outcome"] == "out of moves" and row["delay_frames"] == 8


def test_played_move_targets_pick_the_most_visited_combo():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_net", Path(__file__).parent.parent / "scripts" / "train_net.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    visits = np.array([[0.2, 0.4, 0.1, 0.1, 0.1, 0.1], [0.3, 0.3, 0.1, 0.1, 0.1, 0.1]], np.float32)
    assert np.allclose(module.played_moves(visits), [[0, 1, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0]])


def test_rollout_mix_falls_over_the_rounds():
    from marlio.agents.alphazero.selfplay import mix_for

    assert [round(mix_for(r, 0.5, 0.0, 4), 3) for r in range(6)] == [0.5, 0.375, 0.25, 0.125, 0.0, 0.0]


def test_root_noise_changes_the_root_policy_only(game):
    from marlio.agents.search.mcts.planner import MCTSPlanner

    game.load(game.start)
    planner = MCTSPlanner(game, simulations=8, horizon=8, net=PolicyValueNet(), root_noise=0.25, seed=3)
    result = planner.search(game.start)
    assert np.allclose(result.root.clean_prior, 1 / 6)
    assert not np.allclose(result.root.prior, 1 / 6) and abs(result.root.prior.sum() - 1) < 1e-6
    assert all(np.allclose(n.prior, 1 / 6) for n in result.nodes[1:] if n.prior is not None)


def test_a_self_play_game_saves_samples_and_a_replayable_plan(tmp_path):
    import json
    import subprocess
    import sys

    job = {"level": "1-1", "net": "untrained", "simulations": 4, "rollout_mix": 0.5, "seed": 1,
           "delay": 8, "from_start": 1.0, "explore_moves": 3, "root_noise": 0.25, "stuck": 10,
           "max_moves": 40, "path": str(tmp_path / "g.npz"), "plan": str(tmp_path / "g.json")}
    code = ("import json, sys; from marlio.agents.alphazero.selfplay import play_game; "
            "print(json.dumps(play_game(json.loads(sys.argv[1]))))")
    out = subprocess.run([sys.executable, "-c", code, json.dumps(job)], check=True, capture_output=True,
                         text=True, cwd=Path(__file__).parent.parent).stdout
    row = json.loads(out.strip().splitlines()[-1])
    assert row["moves"] > 0 and row["ended"] in ("died", "cleared", "stuck", "moves")
    plan = json.loads((tmp_path / "g.json").read_text())
    assert plan["actions"][:2] == [0, 0] and len(plan["actions"]) == row["moves"] + 2
