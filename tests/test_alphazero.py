"""AlphaZero step 1-2: the network's inputs, the network, and MCTS guided by it."""

import gc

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
