"""Let plain MCTS play stretches of a level and save what it chose, for training the network.

    python scripts/collect_mcts_data.py --level 1-1 --stretches 40 --out runs/az-data
    python scripts/collect_mcts_data.py --level 1-3 --stretches 40 --out runs/az-data

Step 3 of the AlphaZero plan (``marlio/agents/alphazero/README.md``): the
network gets a head start by copying plain MCTS. Every **stretch** starts
somewhere along MCTS's own winning run (``trained/mcts-<level>.json``),
picked at random, so the whole level gets covered, not only its start. Then
Mario stands still for a random 0-30 frames, so the moment is new (the game
is deterministic: without this every stretch from the same spot would be the
same), and plain MCTS plays up to ``--moves`` moves, 50 simulations each,
until Mario dies, reaches the flag, or the moves run out. At every move it
saves what the network would see, how the simulations split over the
combos, and (after the stretch) the progress that really followed.

Stretches run in parallel, one emulator per process (``--workers``, default
all cores). Each stretch is saved as ``<out>/<level>/stretch_NNN.npz``; a
stretch already saved is skipped, so the command can be stopped and run
again.
"""

import argparse
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

from marlio.agents.alphazero import features
from marlio.agents.alphazero.data import DAMAGE_PENALTY, DEATH_PENALTY, FLAG_BONUS, Stretch

REPO = Path(__file__).resolve().parent.parent


def parse_level(text: str) -> tuple[int, int]:
    world, stage = (int(part) for part in text.split("-"))
    return world, stage


def play_stretch(job: dict) -> tuple[int, int, str, float]:
    """Play one stretch with plain MCTS and save it. Returns (index, samples, how it ended, seconds)."""
    from marlio.agents.search.astar.agent import PlayResult
    from marlio.agents.search.game import Game
    from marlio.agents.search.mcts.planner import MCTSPlanner

    started = time.perf_counter()
    rng = random.Random(job["seed"])
    world, stage = parse_level(job["level"])
    saved = PlayResult.load(REPO / "trained" / f"mcts-{job['level']}.json")
    game = Game(world, stage)
    frames = saved.frames_per_action

    # Go to the start point along the saved run, keeping the last 4 grids.
    start_move = 0 if rng.random() < job["from_start"] else rng.randrange(len(saved.actions) - 10)
    history = features.push(None, game.ram)
    for action in saved.actions[:start_move]:
        game.step(action, frames)
        history = features.push(history, game.ram)
    delay = rng.randint(0, 30)
    for _ in range(delay):
        game.frame(0)

    planner = MCTSPlanner(game, simulations=job["simulations"], seed=job["seed"])
    stretch = Stretch(job["level"], start_move, delay)
    for _ in range(job["moves"]):
        now = game.save()
        ram = game.ram
        before = game.info(ram)
        x = features.encode(history, ram)
        search = planner.search(now)
        action = planner.move(search)
        game.load(now)
        infos = game.step(action, frames)
        info = next((i for i in infos if i.dead or i.cleared), infos[-1])
        reward = float(info.x - before.x)
        if info.power < before.power and not info.dead:
            reward -= DAMAGE_PENALTY
        if info.dead:
            reward -= DEATH_PENALTY
        if info.cleared:
            reward += FLAG_BONUS
        stretch.add(x, search.visit_policy(planner.actions), reward, before.x)
        if info.dead or info.cleared:
            stretch.ended = "died" if info.dead else "cleared"
            break
        history = features.push(history, game.ram)
        planner.advance(action, game.save())
    count = stretch.save(job["path"])
    return job["index"], count, stretch.ended, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="1-1", help="world-stage with a saved MCTS run (1-1 or 1-3)")
    parser.add_argument("--stretches", type=int, default=30, help="how many stretches to play (default 30)")
    parser.add_argument("--moves", type=int, default=400, help="moves per stretch at most (default 400: most stretches end at the flag)")
    parser.add_argument("--simulations", type=int, default=50, help="MCTS simulations per move (default 50)")
    parser.add_argument("--from-start", type=float, default=0.2,
                        help="share of stretches that start at the level start (default 0.2)")
    parser.add_argument("--seed", type=int, default=0, help="first random seed (stretch i uses seed + i)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="processes (default: all cores)")
    parser.add_argument("--out", default="runs/az-data", help="where to save (default runs/az-data)")
    args = parser.parse_args()

    out = Path(args.out) / args.level
    jobs = []
    for i in range(args.stretches):
        path = out / f"stretch_{i:03d}.npz"
        if path.exists():
            continue
        jobs.append({"index": i, "level": args.level, "seed": args.seed + i, "moves": args.moves,
                     "simulations": args.simulations, "from_start": args.from_start, "path": str(path)})
    print(f"{args.level}: {len(jobs)} stretches to play ({args.stretches - len(jobs)} already saved), "
          f"{args.workers} workers", flush=True)
    started = time.perf_counter()
    total = 0
    # stable-retro allows one emulator per process, so every stretch gets a fresh process.
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for index, count, ended, seconds in pool.imap_unordered(play_stretch, jobs):
            total += count
            print(f"  stretch {index:3d}: {count:3d} samples, {ended:7s} ({seconds:.0f} s)"
                  f"   total {total:,} samples, {time.perf_counter() - started:.0f} s", flush=True)
    print(f"done: {total:,} new samples in {out}")


if __name__ == "__main__":
    main()
