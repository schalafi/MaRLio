"""Watch A* play a level, with its search tree drawn over the game.

    python scripts/play_astar.py                          # World 1-1, in a window
    python scripts/play_astar.py --level 1-2
    python scripts/play_astar.py --record videos/astar-1-1.mp4 --no-render
    python scripts/play_astar.py --plan trained/astar-1-1.json --record videos/astar-1-1-clean.mp4 --no-tree

Before every move (every 4 frames) A* searches ahead on the emulator. The
window shows the game, the search tree that chose the move (beside it) and
how many futures each move needed (along the bottom). See
``marlio/agents/search/display.py`` and ``marlio/agents/search/astar/README.md``.

``--record`` saves exactly what the window shows to an .mp4 with the
game's music and sound effects (the emulator plays the sound itself; turn it
off with ``--no-sound``). After the flag the game keeps playing for
``--outro`` seconds (default 10), so the video ends on the castle.

The buttons A* played are saved (``--save-plan``, default
``runs/astar-<level>.json``). ``--plan`` replays a saved run without
searching, which is instant and gives exactly the same game.
"""

import argparse
import time
from pathlib import Path

import numpy as np


from marlio.agents.search.astar.agent import PlayResult, play_level, replay
from marlio.agents.search.astar.planner import AStarPlanner
from marlio.agents.search.display import LevelMap, PartialTree, SearchDisplay
from marlio.agents.search.game import Game
from marlio.video import NES_FPS, LiveViewer, VideoRecorder


def parse_level(text: str) -> tuple[int, int]:
    """"1-2" -> (1, 2)."""
    world, stage = (int(part) for part in text.split("-"))
    return world, stage


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="1-1", help="world-stage, e.g. 1-1 or 4-2 (default 1-1)")
    parser.add_argument("--plan", metavar="JSON", help="replay a run saved by --save-plan instead of searching")
    parser.add_argument("--save-plan", metavar="JSON", help="where to save the buttons played "
                        "(default runs/astar-<level>.json)")
    search = parser.add_argument_group("search")
    search.add_argument("--budget", type=int, default=2000, help="most futures tried per move (default 2000)")
    search.add_argument("--horizon", type=int, default=None,
                        help="how far right of Mario the goal is, in pixels "
                             "(default: the right edge of the screen)")
    search.add_argument("--weight", type=float, default=2.0,
                        help="weighted A*: >1 trusts the distance guess more, fewer nodes (default 2)")
    search.add_argument("--land-goal", action="store_true",
                        help="a goal must be a landing: past the line and standing on ground "
                             "(for levels like 1-3 where the line can sit over a gap)")
    search.add_argument("--retry-budget", type=int, default=0,
                        help="when a search finds no goal, search again with this many futures "
                             "before moving (default 0: off; e.g. 10000)")
    search.add_argument("--rewind", type=int, default=0, metavar="N",
                        help="when Mario dies, go back about 1 s, forbid the move played there and search "
                             "again, up to N times (default 0: off; for hard levels like 1-3)")
    search.add_argument("--commit", type=int, default=1,
                        help="moves of each plan played before searching again (default 1)")
    search.add_argument("--fresh", action="store_true",
                        help="start every search from nothing instead of from the last plan "
                             "(slower, but shows the whole A* search every move)")
    search.add_argument("--max-seconds", type=float, default=400,
                        help="give up after this many seconds of game time (default 400, the level's clock)")
    show = parser.add_argument_group("showing and recording")
    show.add_argument("--no-render", action="store_true", help="don't open a window")
    show.add_argument("--no-tree", action="store_true", help="show the game only: no search tree, text or difficulty strip")
    show.add_argument("--record", metavar="MP4", help="also save the run as a video to this path")
    show.add_argument("--no-sound", action="store_true", help="record the video without sound")
    show.add_argument("--fps", type=int, default=NES_FPS,
                      help="video frame rate: 60 keeps every game frame, 30 every other one (default 60)")
    show.add_argument("--scale", type=int, default=3, help="enlarge the 240x224 screen this many times (default 3)")
    show.add_argument("--explain", type=int, default=0, metavar="N",
                      help="before a move whose search tried at least N futures, pause the game and "
                           "show the tree growing, in the order A* explored it (default off)")
    show.add_argument("--explain-decisions", type=int, default=0, metavar="N",
                      help="pause at every decision: each search that grew at least N new futures "
                           "(instead of just following the last plan), then show the chosen path "
                           "(default off; 5 pauses about 11 times on 1-1)")
    show.add_argument("--explain-seconds", type=float, default=3.0,
                      help="how long each --explain pause lasts (default 3)")
    show.add_argument("--explain-gap", type=float, default=1.0,
                      help="least game seconds between two pauses (default 1)")
    show.add_argument("--map", metavar="PNG",
                      help="save a picture of the whole level showing where A* searched "
                           "(default with --record: next to the video, .map.png)")
    show.add_argument("--outro", type=float, default=10.0,
                      help="seconds to keep playing after the level is cleared (default 10)")
    args = parser.parse_args()

    world, stage = parse_level(args.level)
    saved = PlayResult.load(args.plan) if args.plan else None
    if saved is not None:
        world, stage = saved.world, saved.stage     # a saved run replays on its own level
    game = Game(world, stage)
    drawing = not args.no_render or args.record
    display = SearchDisplay(scale=args.scale, budget=args.budget)
    level_map = LevelMap(budget=args.budget)
    map_path = args.map or (str(Path(args.record).with_suffix(".map.png")) if args.record else None)
    viewer = None if args.no_render else LiveViewer(f"MaRLio: A* on World {world}-{stage}")
    recorder = VideoRecorder(args.record, fps=args.fps) if args.record else None
    sound = recorder is not None and not args.no_sound
    started = time.perf_counter()
    stats = {"lines": [], "tree": None, "banner": None, "last_explained": -10**9, "decisions": 0}

    def show(lines, tree=None, banner=None, silent=False):
        if not drawing:
            return
        if args.no_tree:
            # Gameplay only: the enlarged game, no tree panel, text or difficulty strip.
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

    def explain(tree, frames_played):
        """Freeze the game and grow ``tree`` node by node, in the order A* made them."""
        frames = int(args.explain_seconds * NES_FPS)
        grow = int(frames * (0.6 if args.explain_decisions else 0.75))
        for i in range(frames):
            if i < grow:
                count = max(1, round(len(tree.nodes) * ((i + 1) / grow) ** 2))
                view = PartialTree(tree.nodes[:count], tree.goal_x)
                lines = [f"searching... {count - 1:,} futures tried"]
            else:
                view = tree
                lines = [f"done: {len(tree.nodes) - 1:,} futures tried", f"plan: {len(tree.plan())} moves"]
            dead = sum(node.status == "dead" for node in view.nodes)
            if args.explain_decisions:
                banner = (f"DECISION {stats['decisions']}: A* looks ahead" if i < grow
                          else f"DECISION {stats['decisions']}: A* picks the yellow path")
            else:
                banner = "PAUSED: how A* picks this move"
            show(lines + [f"Mario dies in {dead}"], view, banner=banner, silent=True)
        stats["last_explained"] = frames_played

    played = {"frames": 0}

    def on_frame(game, info, tree):
        played["frames"] += 1
        if tree is not None and tree is not stats["tree"]:
            level_map.add_search(tree)
            grown = sum(node.status == "expanded" for node in tree.nodes)
            wanted = ((args.explain and len(tree.nodes) > args.explain)
                      or (args.explain_decisions and grown >= args.explain_decisions))
            if (wanted and drawing and not args.no_tree
                    and played["frames"] - stats["last_explained"] >= args.explain_gap * NES_FPS):
                stats["decisions"] += 1
                explain(tree, played["frames"])
        level_map.add_frame(game.screen(), info.screen_left)
        stats["tree"] = tree
        lines = [f"World {world}-{stage}   x {info.x}"]
        if tree is not None:
            expanded = sum(node.status == "expanded" for node in tree.nodes)
            dead = sum(node.status == "dead" for node in tree.nodes)
            lines += [f"futures tried {len(tree.nodes) - 1:,}  (grown {expanded:,})",
                      f"Mario dies in {dead:,}",
                      f"plan {len(tree.plan())} moves" + (", reaches the goal" if tree.reached_goal
                                                          else ", no way to the goal")]
        stats["lines"] = lines
        stats["banner"] = "CLEARED!" if info.cleared else None
        show(lines, tree, stats["banner"])

    def on_rewind(game, moves):
        # Mario died: hold the death for 1.5 s (silent), then the run goes back.
        info = game.info()
        lines = [f"World {world}-{stage}   x {info.x}", "Mario died.",
                 f"Going back {moves} moves to try another way"]
        for _ in range(int(1.5 * NES_FPS)):
            show(lines, None, banner="DIED: rewind and try another move", silent=True)

    if args.plan:
        result = replay(game, saved, on_frame=on_frame)
    else:
        planner = AStarPlanner(game, budget=args.budget, horizon=args.horizon, weight=args.weight,
                               land_goal=args.land_goal, retry_budget=args.retry_budget)
        result = play_level(planner, commit=args.commit, max_frames=int(args.max_seconds * NES_FPS),
                            reuse_plan=not args.fresh, rewind=args.rewind,
                            on_frame=on_frame, on_rewind=on_rewind)
        path = Path(args.save_plan or f"runs/astar-{world}-{stage}.json")
        result.save(path)
        print(f"saved the buttons played to {path}")
    seconds = time.perf_counter() - started
    print(f"reached x={result.x} in {result.frames} frames ({result.frames / NES_FPS:.1f} s of game)"
          + (", LEVEL CLEARED" if result.cleared else ", died" if result.died else "")
          + (f"; searched {result.nodes:,} futures" if result.nodes else "")
          + (f"; rewound {result.rewinds} times" if result.rewinds else "")
          + f"; took {seconds:.0f} s")

    # After the flag, keep playing (no buttons) so the video ends on Mario
    # walking into the castle and the fireworks.
    if result.cleared and drawing:
        for _ in range(int(args.outro * NES_FPS)):
            game.frame(0)
            level_map.add_frame(game.screen(), game.info().screen_left)
            show(stats["lines"], stats["tree"], stats["banner"])

    if map_path and level_map.moves:
        Path(map_path).parent.mkdir(parents=True, exist_ok=True)
        level_map.image(f"A* on World {world}-{stage}: where it had to think "
                        "(brighter = more futures tried there)").save(map_path)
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
