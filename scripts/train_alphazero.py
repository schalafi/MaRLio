"""AlphaZero self-play: play with search, learn from the games, repeat.

    python scripts/train_alphazero.py --out runs/az-selfplay              # 1-1 and 1-3, 12 rounds
    python scripts/train_alphazero.py --out runs/az-selfplay --rounds 20  # carry on to round 20

Every **round**:

1. **Play** ``--games`` games per level, in parallel (one emulator per
   process), with MCTS guided by the current network: ``--simulations``
   per move, root noise and a random first few moves for variety, and a
   share of random rollouts that starts at ``--mix-start`` and falls to
   ``--mix-end`` over ``--mix-rounds`` rounds. Each game's samples are
   saved to ``<out>/games/round_NN/``.
2. **Learn**: train the network for ``--epochs`` passes over the games of
   the last ``--window`` rounds (older games came from a weaker network).
3. **Test**: play every level from the start (standing still 0, 12 and 24
   frames), with no noise and no random moves: once with the **network
   alone** and once with **network + search** (this round's mix). The
   buttons of each test game go to ``<out>/tests/`` (replay one with
   ``play_mcts.py --plan``).

Writes ``<out>/net_round_NN.json`` and ``<out>/net_latest.json`` every round,
one row per round to ``<out>/log.csv``, and one row per test game to
``<out>/tests.csv``. Run the same command again to carry on from the last
finished round. See ``marlio/agents/alphazero/README.md``.
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from marlio.agents.alphazero.data import load_samples
from marlio.agents.alphazero.network import PolicyValueNet, load_net
from marlio.agents.alphazero.selfplay import mix_for, play_game
from marlio.agents.alphazero.train import train


def append_csv(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="runs/az-selfplay")
    parser.add_argument("--levels", nargs="+", default=["1-1", "1-3"])
    parser.add_argument("--start", default="untrained", help="network of round 0 (default: untrained)")
    parser.add_argument("--rounds", type=int, default=12, help="play/learn/test rounds in total (default 12)")
    parser.add_argument("--games", type=int, default=20, help="self-play games per level per round (default 20)")
    parser.add_argument("--simulations", type=int, default=32, help="simulations per move (default 32)")
    parser.add_argument("--mix-start", type=float, default=0.5, help="rollout mix in round 1 (default 0.5)")
    parser.add_argument("--mix-end", type=float, default=0.0, help="rollout mix at the end (default 0)")
    parser.add_argument("--mix-rounds", type=int, default=8, help="rounds to go from start to end mix (default 8)")
    parser.add_argument("--root-noise", type=float, default=0.25, help="share of Dirichlet noise at the root (default 0.25)")
    parser.add_argument("--explore-moves", type=int, default=15,
                        help="first moves of a game drawn in proportion to visits (default 15)")
    parser.add_argument("--from-start", type=float, default=0.3, help="share of games at the level start (default 0.3)")
    parser.add_argument("--stuck", type=int, default=60, help="end a game after this many moves with no new x (default 60)")
    parser.add_argument("--policy-target", choices=("played", "visits"), default="played",
                        help="what the policy learns: the move played (default; step 3 showed the visit split "
                             "is too flat to learn from) or the search's visit split (textbook AlphaZero)")
    parser.add_argument("--window", type=int, default=4, help="train on the games of the last N rounds (default 4)")
    parser.add_argument("--epochs", type=int, default=6, help="training passes per round (default 6)")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--test-delays", type=int, nargs="+", default=[0, 12, 24])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(vars(args), indent=1))
    latest = out / "net_latest.json"
    done = 0
    if latest.exists():
        net = load_net(str(latest))
        done = int(net.meta.get("round", 0))
        print(f"carrying on after round {done} ({latest})")
    else:
        net = PolicyValueNet(seed=args.seed) if args.start == "untrained" else load_net(args.start)
        net.meta["round"] = 0
        net.save(out / "net_round_00.json")
        net.save(latest)
    started = time.perf_counter()
    pool = mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1)

    for round_ in range(done + 1, args.rounds + 1):
        t0 = time.perf_counter()
        mix = mix_for(round_ - 1, args.mix_start, args.mix_end, args.mix_rounds)
        games_dir = out / "games" / f"round_{round_:02d}"
        jobs = [{"level": level, "net": str(latest), "simulations": args.simulations, "rollout_mix": mix,
                 "seed": args.seed * 100_000 + round_ * 1000 + i + 500 * k, "from_start": args.from_start,
                 "explore_moves": args.explore_moves, "root_noise": args.root_noise, "stuck": args.stuck,
                 "policy_target": args.policy_target, "path": str(games_dir / f"{level}_{i:03d}.npz")}
                for k, level in enumerate(args.levels) for i in range(args.games)]
        print(f"\nround {round_}: playing {len(jobs)} games (rollout mix {mix:.2f})", flush=True)
        games = []
        for row in pool.imap_unordered(play_game, jobs):
            games.append(row)
            print(f"  {row['level']} from move {row['start_move']:3d}: {row['ended']:7s} x {row['x']:5d}, "
                  f"{row['samples']} samples ({row['wall_seconds']:.0f} s)", flush=True)
        t_play = time.perf_counter() - t0

        # Learn from the last few rounds' games.
        paths = sorted(p for r in range(max(1, round_ - args.window + 1), round_ + 1)
                       for p in (out / "games" / f"round_{r:02d}").glob("*.npz"))
        data = load_samples(paths)
        rows = train(net, data, epochs=args.epochs, lr=args.lr, validation=0.1, seed=round_,
                     log=lambda line: print("  " + line, flush=True), keep_best=False)
        net.meta["round"] = round_
        net.meta["steps"] = int(net.meta.get("steps", 0)) + args.epochs
        net.save(out / f"net_round_{round_:02d}.json")
        net.save(latest)
        t_learn = time.perf_counter() - t0 - t_play

        # Test: from the level start, no noise, no random moves.
        tests = [{"level": level, "net": str(latest), "simulations": sims, "rollout_mix": mix if sims else 0.0,
                  "seed": d, "delay": d, "from_start": 1.0, "stuck": 150,
                  "plan": str(out / "tests" / f"round_{round_:02d}_{level}_sims{sims}_delay{d}.json")}
                 for level in args.levels for sims in (0, args.simulations) for d in args.test_delays]
        (out / "tests").mkdir(exist_ok=True)
        results = sorted(pool.imap_unordered(play_game, tests),
                         key=lambda r: (r["level"], r["simulations"], r["delay"]))
        append_csv(out / "tests.csv", [{"round": round_, **r} for r in results])
        t_test = time.perf_counter() - t0 - t_play - t_learn

        summary = {"round": round_, "rollout_mix": round(mix, 3), "games": len(games),
                   "samples": len(data["x"]),
                   "self_play_cleared": sum(g["ended"] == "cleared" for g in games),
                   "self_play_died": sum(g["ended"] == "died" for g in games),
                   "self_play_stuck": sum(g["ended"] == "stuck" for g in games),
                   "held_out_policy": round(rows[-1]["val_policy"], 3), "held_out_value": round(rows[-1]["val_value"], 3),
                   "value_off_px": round(rows[-1]["val_value_error_px"], 1)}
        for level in args.levels:
            for sims in (0, args.simulations):
                group = [r for r in results if r["level"] == level and r["simulations"] == sims]
                name = f"{level}_{'alone' if sims == 0 else f'sims{sims}'}"
                summary[name + "_cleared"] = sum(r["ended"] == "cleared" for r in group)
                summary[name + "_best_x"] = max(r["x"] for r in group)
        summary.update({"play_s": round(t_play), "learn_s": round(t_learn), "test_s": round(t_test),
                        "total_min": round((time.perf_counter() - started) / 60, 1)})
        append_csv(out / "log.csv", [summary])
        print("  " + "  ".join(f"{k} {v}" for k, v in summary.items()), flush=True)
    pool.close()
    print(f"done: {out / 'log.csv'}")


if __name__ == "__main__":
    main()
