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
    args = parser.parse_args()

    paths = sorted(p for folder in args.data for p in Path(folder).glob("stretch_*.npz"))
    data = load_samples(paths)
    print(f"{len(data['x']):,} samples from {len(paths)} stretches in {', '.join(args.data)}")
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
