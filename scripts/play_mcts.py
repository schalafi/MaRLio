"""Watch Monte Carlo Tree Search play a level, with its search tree drawn beside the game.

    python scripts/play_mcts.py                           # World 1-1, in a window
    python scripts/play_mcts.py --level 1-3 --rewind 400
    python scripts/play_mcts.py --record videos/mcts-1-1.mp4 --no-render
    python scripts/play_mcts.py --plan trained/mcts-1-1.json --record videos/mcts-1-1-clean.mp4 --no-tree

Before every move (every 4 frames) MCTS runs ``--simulations`` simulations
on the emulator: select a path down the tree by UCB1, try one new combo,
play on with random running jumps, and score where Mario ended up. Then it
plays the move it visited most. The panel shows the tree: thicker branches
were visited more, red ones end in death, yellow is the most-visited path.
See ``marlio/agents/search/mcts/README.md``.

``--net`` adds a neural network, the AlphaZero way: its policy tells the
search which combos to try first (PUCT) and its value replaces the random
rollouts. ``--net untrained`` uses a fresh network that knows nothing yet;
``--net nets/x.json`` a saved one. ``--net ... --simulations 0`` lets the
network play alone, with no search. See ``marlio/agents/alphazero/README.md``.

    python scripts/play_mcts.py --net untrained --no-render
    python scripts/play_mcts.py --net untrained --rollout-mix 0.5 --no-render

``--record`` saves what the window shows to an .mp4 with the game's sound;
after the flag the game keeps playing for ``--outro`` seconds (default 10).
The buttons played are saved (``--save-plan``, default
``runs/mcts-<level>.json``); ``--plan`` replays a saved run without searching.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from marlio.agents.search.astar.agent import PlayResult, replay
from marlio.agents.search.display import LevelMap, SearchDisplay
from marlio.agents.search.game import Game
from marlio.agents.search.mcts.agent import play_level
from marlio.agents.search.mcts.planner import MCTSPlanner
from marlio.video import NES_FPS, LiveViewer, VideoRecorder

LEGEND = (("grown", "expanded"), ("leaf", "open"), ("rollout", "rollout"), ("dies", "dead"),
          ("most visited", "plan"))


def parse_level(text: str) -> tuple[int, int]:
    world, stage = (int(part) for part in text.split("-"))
    return world, stage


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="1-1", help="world-stage, e.g. 1-1 or 1-3 (default 1-1)")
    parser.add_argument("--plan", metavar="JSON", help="replay a run saved by --save-plan instead of searching")
    parser.add_argument("--save-plan", metavar="JSON", help="where to save the buttons played "
                        "(default runs/mcts-<level>.json)")
    search = parser.add_argument_group("search")
    search.add_argument("--simulations", type=int, default=50, help="simulations per move (default 50)")
    search.add_argument("--horizon", type=int, default=20,
                        help="moves (of 4 frames) each simulation looks ahead, tree + rollout (default 20)")
    search.add_argument("--c", type=float, default=0.5, help="UCB1 exploration constant (default 0.5)")
    search.add_argument("--backup", choices=("max", "mean"), default="max",
                        help="score kept per node: the best found below it, or the average (default max)")
    search.add_argument("--no-graft", action="store_true",
                        help="plain MCTS: don't add record-breaking rollouts to the tree (slower on 1-3)")
    search.add_argument("--seed", type=int, default=0, help="random seed for the rollouts (default 0)")
    search.add_argument("--rewind", type=int, default=0, metavar="N",
                        help="when Mario dies, go back about 1 s, forbid the move played there and search "
                             "again, up to N times (default 0: off; e.g. 400 for 1-3)")
    search.add_argument("--fresh", action="store_true",
                        help="start every move with an empty tree instead of keeping the subtree")
    search.add_argument("--max-seconds", type=float, default=400,
                        help="give up after this many seconds of game time (default 400, the level's clock)")
    network = parser.add_argument_group("neural network (AlphaZero)")
    network.add_argument("--net", metavar="JSON", help="guide the search with a network: a saved one, "
                         "or 'untrained' for a fresh one (default: none, plain MCTS)")
    network.add_argument("--c-puct", type=float, default=1.5,
                         help="with --net: PUCT exploration constant (default 1.5)")
    network.add_argument("--rollout-mix", type=float, default=0.0,
                         help="with --net: how much of a random rollout to blend into the network's "
                              "value, 0..1 (default 0: value only)")
    show = parser.add_argument_group("showing and recording")
    show.add_argument("--no-render", action="store_true", help="don't open a window")
    show.add_argument("--no-tree", action="store_true", help="show the game only, without the tree and strip")
    show.add_argument("--record", metavar="MP4", help="also save the run as a video to this path")
    show.add_argument("--no-sound", action="store_true", help="record the video without sound")
    show.add_argument("--fps", type=int, default=NES_FPS, help="video frame rate (default 60)")
    show.add_argument("--scale", type=int, default=3, help="enlarge the 240x224 screen this many times (default 3)")
    show.add_argument("--map", metavar="PNG", help="save a picture of the whole level showing where MCTS "
                      "searched (default with --record: next to the video, .map.png)")
    show.add_argument("--outro", type=float, default=10.0,
                      help="seconds to keep playing after the level is cleared (default 10)")
    args = parser.parse_args()

    world, stage = parse_level(args.level)
    saved = PlayResult.load(args.plan) if args.plan else None
    if saved is not None:
        world, stage = saved.world, saved.stage     # a saved run replays on its own level
    game = Game(world, stage)
    drawing = not args.no_render or args.record
    budget = max(200, 3 * args.simulations)
    display = SearchDisplay(scale=args.scale, title="MCTS + network" if args.net else "MCTS", budget=budget, legend=LEGEND,
                            subtitle="left = now, right = later; thicker = visited more")
    level_map = LevelMap(budget=budget)
    map_path = args.map or (str(Path(args.record).with_suffix(".map.png")) if args.record else None)
    viewer = None if args.no_render else LiveViewer(f"MaRLio: MCTS on World {world}-{stage}")
    recorder = VideoRecorder(args.record, fps=args.fps) if args.record else None
    sound = recorder is not None and not args.no_sound
    started = time.perf_counter()
    stats = {"lines": [], "tree": None, "banner": None}

    def show(lines, tree=None, banner=None, silent=False):
        if not drawing:
            return
        if args.no_tree:
            screen = game.screen()
            frame = np.repeat(np.repeat(screen, args.scale, axis=0), args.scale, axis=1)
        else:
            frame = display.draw(game.screen(), game.info().screen_left, tree, lines, banner)
        if viewer is not None:
            viewer.show(frame)
        if recorder is not None:
            audio = game.audio() if sound else None
            if audio is not None and silent:
                audio = np.zeros_like(audio)
            recorder.add(frame, audio)

    def on_frame(game, info, tree):
        if tree is not None and tree is not stats["tree"]:
            level_map.add_search(tree)
        level_map.add_frame(game.screen(), info.screen_left)
        stats["tree"] = tree
        lines = [f"World {world}-{stage}   x {info.x}"]
        if tree is not None:
            dead = sum(node.status == "dead" for node in tree.nodes)
            lines += [f"{tree.simulations} simulations, tree {len(tree.nodes) - 1:,} futures",
                      f"Mario dies in {dead:,} of them",
                      f"most-visited path {len(tree.plan())} moves"]
        stats["lines"] = lines
        stats["banner"] = "CLEARED!" if info.cleared else None
        show(lines, tree, stats["banner"])

    def on_rewind(game, moves):
        info = game.info()
        lines = [f"World {world}-{stage}   x {info.x}", "Mario died.",
                 f"Going back {moves} moves to try another way"]
        for _ in range(int(1.5 * NES_FPS)):
            show(lines, None, banner="DIED: rewind and try another move", silent=True)

    if args.plan:
        result = replay(game, saved, on_frame=on_frame)
    else:
        net = None
        if args.net:
            from marlio.agents.alphazero.network import load_net

            net = load_net(args.net)
            print(f"network: {args.net} ({net.weight_count:,} weights)")
        planner = MCTSPlanner(game, simulations=args.simulations, horizon=args.horizon, c=args.c,
                              backup=args.backup, seed=args.seed, graft=not args.no_graft,
                              net=net, c_puct=args.c_puct, rollout_mix=args.rollout_mix)
        result = play_level(planner, max_frames=int(args.max_seconds * NES_FPS), on_frame=on_frame,
                            rewind=args.rewind, on_rewind=on_rewind, reuse_tree=not args.fresh)
        path = Path(args.save_plan or f"runs/mcts-{world}-{stage}.json")
        result.save(path)
        print(f"saved the buttons played to {path}")
    seconds = time.perf_counter() - started
    print(f"reached x={result.x} in {result.frames} frames ({result.frames / NES_FPS:.1f} s of game)"
          + (", LEVEL CLEARED" if result.cleared else ", died" if result.died else "")
          + (f"; ran {result.nodes:,} simulations" if result.nodes else "")
          + (f"; rewound {result.rewinds} times" if result.rewinds else "")
          + f"; took {seconds:.0f} s")

    if result.cleared and drawing:
        for _ in range(int(args.outro * NES_FPS)):
            game.frame(0)
            level_map.add_frame(game.screen(), game.info().screen_left)
            show(stats["lines"], stats["tree"], stats["banner"])

    if map_path and level_map.moves:
        Path(map_path).parent.mkdir(parents=True, exist_ok=True)
        level_map.image(f"MCTS on World {world}-{stage}: where it searched "
                        "(brighter = more of its tree there)").save(map_path)
        print(f"saved the level map to {map_path}")
    if viewer is not None:
        viewer.close()
    if recorder is not None:
        recorder.close()
        print(f"saved {recorder.path} ({recorder.seconds:.1f} s at {recorder.fps} fps"
              + (", with sound)" if sound else ")"))
    return 0 if result.cleared else 1


if __name__ == "__main__":
    raise SystemExit(main())
