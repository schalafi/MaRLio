"""Train the AlphaZero network on samples saved by collect_mcts_data.py.

    python scripts/train_net.py runs/az-data/1-1 runs/az-data/1-3 --out nets/head-start.json

Starts from an untrained network (or ``--start``) and trains its policy to
copy the search's choices and its value to predict the progress that
followed (see ``marlio/agents/alphazero/train.py``). Writes the network
(``--out``) and its learning curve (``<out>.log.csv``).
"""

import argparse
import csv
import time
from pathlib import Path

from marlio.agents.alphazero.data import load_samples
from marlio.agents.alphazero.network import PolicyValueNet, load_net
from marlio.agents.alphazero.train import train


def played_moves(visits):
    """The move the search played at each sample: its most-visited combo (shared on a tie).

    Plain MCTS's 50 simulations split almost evenly over the combos (on 1-1
    its top combo gets ~32% of them on average), because many moves are
    about as good, mid-jump above all. That split tells the network little,
    so by default it copies the decision itself instead ("behaviour cloning").
    """
    top = visits == visits.max(axis=1, keepdims=True)
    return (top / top.sum(axis=1, keepdims=True)).astype(visits.dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="+", help="folders of stretch_*.npz files")
    parser.add_argument("--out", required=True, help="where to save the trained network (.json)")
    parser.add_argument("--start", default="untrained", help="network to start from (default: untrained)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-target", choices=("played", "visits"), default="played",
                        help="what the policy copies: the move plain MCTS played (default), or how its "
                             "simulations split over the combos (AlphaZero's usual target)")
    args = parser.parse_args()

    paths = sorted(p for folder in args.data for p in Path(folder).glob("stretch_*.npz"))
    data = load_samples(paths)
    print(f"{len(data['x']):,} samples from {len(paths)} stretches in {', '.join(args.data)}")
    if args.policy_target == "played":
        data["policy"] = played_moves(data["policy"])
    net = PolicyValueNet(seed=args.seed) if args.start == "untrained" else load_net(args.start)
    started = time.perf_counter()
    rows = train(net, data, epochs=args.epochs, batch=args.batch, lr=args.lr,
                 weight_decay=args.weight_decay, value_weight=args.value_weight, seed=args.seed)
    net.meta["trained_on"] = list(net.meta.get("trained_on", [])) + [str(Path(d)) for d in args.data]
    net.meta["steps"] = int(net.meta.get("steps", 0)) + args.epochs
    net.save(args.out)
    log = Path(args.out).with_suffix(".log.csv")
    with open(log, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["kept"])
        writer.writeheader()
        writer.writerows(rows)
    kept = max(i for i, row in enumerate(rows) if row.get("kept"))
    print(f"saved {args.out} (weights from epoch {kept}) and {log}; took {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
