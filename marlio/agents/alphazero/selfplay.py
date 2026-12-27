"""Self-play: the network plays with search, and learns from its own games.

This is the AlphaZero loop (step 4):

    repeat:
      1. PLAY   many games: MCTS guided by the current network picks every move
      2. LEARN  train the network on those games (and the last few rounds' games)
      3. TEST   play 1-1 and 1-3 with the new network, alone and with search

Why it fixes what the head start (step 3) couldn't: copying plain MCTS only
showed the network moments on MCTS's winning path. In self-play the network
sees the moments *its own* search gets into, the pipe it is stuck against,
the jump that falls short, and learns what really happened after them.

What a game records is the same as in step 3 (``data.Stretch``): at every
move, what the network saw, the search's choice (policy target) and the
progress that really followed (value target).

**Exploration.** The game is deterministic, and a network that always picks
the same move would play the same game forever. So in self-play (not in
tests):

* games start at a random point along a known winning run, or at the level
  start, after standing still for 0-30 frames (as in step 3);
* the root's policy gets random noise (AlphaZero's Dirichlet noise), so the
  search sometimes looks hard at a move the network dislikes;
* for the first ``explore_moves`` moves the move is drawn at random in
  proportion to the search's visits, not always the most visited.

**Rollouts are phased out.** The first rounds use half random rollouts,
half network value (``rollout_mix`` 0.5), because a new network's value is
blind (it got stuck at the tall pipe of 1-1). Each round lowers the mix,
until the network judges moments on its own.

A game ends when Mario dies, reaches the flag, or makes no new progress for
``stuck`` moves. "Stuck" is a real outcome, not a cut: no more progress
was coming, so those moments' value targets (about 0) are honest, and they
are exactly the moments the head start never saw.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np

from marlio.agents.alphazero import features
from marlio.agents.alphazero.data import DAMAGE_PENALTY, DEATH_PENALTY, FLAG_BONUS, Stretch

REPO = Path(__file__).resolve().parents[3]


def _level(text: str) -> tuple[int, int]:
    world, stage = (int(part) for part in text.split("-"))
    return world, stage


def play_game(job: dict) -> dict:
    """Play one game with the network and MCTS; save its samples if ``job["path"]`` is set.

    ``job`` keys: level, net (path or "untrained"), simulations, rollout_mix,
    seed, and for self-play: from_start (share of games at the level start),
    explore_moves, root_noise, path. Tests use from_start 1, delay frames
    ``delay``, explore_moves 0, root_noise 0 and no path.
    """
    from marlio.agents.alphazero.network import load_net
    from marlio.agents.search.astar.agent import PlayResult
    from marlio.agents.search.game import Game
    from marlio.agents.search.mcts.planner import MCTSPlanner

    started = time.perf_counter()
    rng = random.Random(job["seed"])
    world, stage = _level(job["level"])
    game = Game(world, stage)
    frames = 4

    # Where to start: the level start, or a random point along a known winning run.
    history = features.push(None, game.ram)
    start_move = 0
    run = REPO / "trained" / f"mcts-{job['level']}.json"
    if rng.random() >= job.get("from_start", 1.0) and run.exists():
        saved = PlayResult.load(run).actions
        start_move = rng.randrange(max(1, len(saved) - 10))
        for action in saved[:start_move]:
            game.step(action, frames)
            history = features.push(history, game.ram)
    delay = job["delay"] if "delay" in job else rng.randint(0, 30)
    game.step(0, delay // frames * frames)

    net = load_net(job["net"])
    planner = MCTSPlanner(game, simulations=job["simulations"], net=net, seed=job["seed"],
                          rollout_mix=job.get("rollout_mix", 0.0), root_noise=job.get("root_noise", 0.0))
    stretch = Stretch(job["level"], start_move, delay)
    best_x, since_best, best_reached = 0, 0, 0
    played_actions = [0] * (delay // frames) if start_move == 0 else []
    explore = job.get("explore_moves", 0)
    for move in range(job.get("max_moves", 1500)):
        now = game.save()
        ram = game.ram
        before = game.info(ram)
        x = features.encode(history, ram)
        search = planner.search(now)
        visits = search.visit_policy(planner.actions)
        if move < explore and search.root.children:
            alive = {kid.action for kid in search.root.children if kid.status != "dead"}
            weights = [v if a in alive else 0.0 for a, v in zip(planner.actions, visits)]
            action = rng.choices(planner.actions, weights)[0] if sum(weights) else planner.move(search)
        else:
            action = planner.move(search)
        game.load(now)
        played_actions.append(action)
        infos = game.step(action, frames)
        info = next((i for i in infos if i.dead or i.cleared), infos[-1])
        best_reached = max(best_x, info.x)
        reward = float(info.x - before.x)
        if info.power < before.power and not info.dead:
            reward -= DAMAGE_PENALTY
        if info.dead:
            reward -= DEATH_PENALTY
        if info.cleared:
            reward += FLAG_BONUS
        played = np.zeros(len(planner.actions), np.float32)
        played[planner.actions.index(action)] = 1
        stretch.add(x, played if job.get("policy_target", "played") == "played" else visits, reward, before.x)
        if info.dead or info.cleared:
            stretch.ended = "died" if info.dead else "cleared"
            break
        if info.x > best_x:
            best_x, since_best = info.x, 0
        else:
            since_best += 1
            if since_best >= job.get("stuck", 60):
                stretch.ended = "stuck"
                break
        history = features.push(history, game.ram)
        planner.advance(action, game.save())
    count = stretch.save(job["path"]) if job.get("path") else len(stretch.rewards)
    if job.get("plan") and start_move == 0:
        # The buttons, so ``play_mcts.py --plan`` can replay the game as a video.
        plan = PlayResult(world, stage, frames, played_actions, len(played_actions) * frames,
                          best_reached, stretch.ended == "cleared", stretch.ended == "died",
                          algorithm="alphazero")
        plan.save(job["plan"])
    return {"level": job["level"], "simulations": job["simulations"],
            "rollout_mix": round(job.get("rollout_mix", 0.0), 3), "seed": job["seed"],
            "start_move": start_move, "delay": delay,
            "ended": stretch.ended, "x": best_reached, "moves": len(stretch.rewards), "samples": count,
            "game_seconds": round(len(stretch.rewards) * frames / 60, 1),
            "wall_seconds": round(time.perf_counter() - started, 1)}


def mix_for(iteration: int, start: float, end: float, over: int) -> float:
    """The rollout mix of a round: from ``start`` down to ``end`` over ``over`` rounds, then ``end``."""
    if over <= 0:
        return end
    return start + (end - start) * min(1.0, iteration / over)
