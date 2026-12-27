"""Test a network on whole levels: alone, and guiding MCTS with a few simulations.

    python scripts/eval_net.py nets/head-start.json --levels 1-1 1-3 --runs 10 --simulations 0 10 50

Each run starts the level after a random 0-30 frames of standing still (the
same delays for every setting, so they compare fairly), then plays until
Mario reaches the flag, dies, or makes no new progress for ``--stuck`` moves.

``--simulations 0`` is the network alone: at every move it plays the combo
its policy likes best, with no search at all. Plain MCTS can't do this, so
it is the test that the network *learned* something. Other numbers are MCTS
guided by the network (PUCT + value, no rollouts).

Writes one row per run to ``<out>/eval.csv`` and the buttons of each run to
``<out>/<level>-sims<N>-run<K>.json``, which ``play_mcts.py --plan`` turns
into a video.
"""

import argparse
import csv
import multiprocessing as mp
import os
import random
import time
from pathlib import Path


def run_one(job: dict) -> dict:
    from marlio.agents.alphazero.network import load_net
    from marlio.agents.search.astar.agent import PlayResult
    from marlio.agents.search.game import Game
    from marlio.agents.search.mcts.planner import MCTSPlanner

    started = time.perf_counter()
    world, stage = (int(p) for p in job["level"].split("-"))
    game = Game(world, stage)
    net = load_net(job["net"])
    planner = MCTSPlanner(game, simulations=job["simulations"], net=net, seed=job["run"],
                          rollout_mix=job.get("rollout_mix", 0.0))
    result = PlayResult(world, stage, planner.frames, algorithm="alphazero")
    # Stand still first. Saved runs hold every action for 4 frames, so the
    # delay is whole "nothing" moves (0-7 moves = 0-28 frames), and a replay
    # of the saved run stands still just as long.
    result.actions = [0] * (job["delay"] // planner.frames)
    game.step(0, len(result.actions) * planner.frames)
    best_x, since_best, outcome = 0, 0, "stuck"
    for _ in range(job["max_moves"]):
        now = game.save()
        search = planner.search(now)
        action = planner.move(search)
        game.load(now)
        result.actions.append(action)
        infos = game.step(action, planner.frames)
        info = next((i for i in infos if i.dead or i.cleared), infos[-1])
        result.frames = len(result.actions) * planner.frames
        result.x = max(result.x, info.x)
        if info.dead or info.cleared:
            outcome = "died" if info.dead else "cleared"
            result.died, result.cleared = info.dead, info.cleared
            break
        if info.x > best_x:
            best_x, since_best = info.x, 0
        else:
            since_best += 1
            if since_best >= job["stuck"]:
                break
        planner.advance(action, game.save())
    else:
        outcome = "out of moves"
    result.save(job["plan"])
    return {"level": job["level"], "simulations": job["simulations"], "run": job["run"],
            "delay_frames": job["delay"] // planner.frames * planner.frames,
            "rollout_mix": job.get("rollout_mix", 0.0), "outcome": outcome, "x": result.x, "game_seconds": round(result.frames / 60, 1),
            "wall_seconds": round(time.perf_counter() - started, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("net", help="network file, or 'untrained'")
    parser.add_argument("--levels", nargs="+", default=["1-1", "1-3"])
    parser.add_argument("--runs", type=int, default=10, help="runs per level and setting (default 10)")
    parser.add_argument("--simulations", type=int, nargs="+", default=[0, 10, 50])
    parser.add_argument("--stuck", type=int, default=150, help="stop after this many moves with no new x (default 150, 10 s)")
    parser.add_argument("--max-moves", type=int, default=1500)
    parser.add_argument("--rollout-mix", type=float, default=0.0,
                        help="blend random rollouts into the value, 0..1 (default 0: value only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", default="runs/az-eval")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    delays = [rng.randint(0, 30) for _ in range(args.runs)]
    jobs = [{"net": args.net, "level": level, "simulations": sims, "run": k, "delay": delays[k],
             "stuck": args.stuck, "max_moves": args.max_moves, "rollout_mix": args.rollout_mix,
             "plan": str(out / f"{level}-sims{sims}-run{k}.json")}
            for level in args.levels for sims in args.simulations for k in range(args.runs)]
    rows = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            print(f"  {row['level']} sims {row['simulations']:3d} run {row['run']}: {row['outcome']:8s} "
                  f"x {row['x']:5d}  ({row['game_seconds']} s of game, {row['wall_seconds']} s)", flush=True)
    rows.sort(key=lambda r: (r["level"], r["simulations"], r["run"]))
    with open(out / "eval.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{args.net}" + (f", rollout mix {args.rollout_mix:g}" if args.rollout_mix else ""))
    print("level  simulations  cleared  median x  best x")
    for level in args.levels:
        for sims in args.simulations:
            group = [r for r in rows if r["level"] == level and r["simulations"] == sims]
            xs = sorted(r["x"] for r in group)
            cleared = sum(r["outcome"] == "cleared" for r in group)
            print(f"{level:5s}  {sims:11d}  {cleared:3d}/{len(group):<3d}  {xs[len(xs) // 2]:8d}  {xs[-1]:6d}")
    print(f"rows in {out / 'eval.csv'}")


if __name__ == "__main__":
    main()
