"""Watch Go-Explore explore a level, with its archive drawn as a map that fills in.

    python scripts/play_goexplore.py                          # World 1-1, in a window
    python scripts/play_goexplore.py --level 1-3
    python scripts/play_goexplore.py --record videos/goexplore-1-1.mp4 --no-render
    python scripts/play_goexplore.py --plan trained/goexplore-1-1.json --clean --record videos/goexplore-1-1-clean.mp4

Go-Explore keeps an *archive* of the places (cells) Mario has reached and
the quickest buttons to each. Every iteration it chooses a cell (rarely
chosen ones first), loads its savestate, presses random buttons from there,
and adds every new cell it reaches. It stops when a cell is at the flag.
See ``marlio/agents/search/goexplore/README.md``.

The video has three parts: the first ``--teach`` iterations at real speed,
step by step (choose, go, explore, update); then a time-lapse of the rest
of the exploration (silent; one picture per iteration at first, then
fewer and fewer as the run goes on); then the run it found, from the start
of the level, at real speed with sound, and ``--outro`` seconds after the
flag. The buttons of that run are saved (``--save-plan``, default
``runs/goexplore-<level>.json``); ``--plan`` replays a saved run.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from marlio.agents.search.astar.agent import PlayResult, replay
from marlio.agents.search.game import Game
from marlio.agents.search.goexplore.display import ExploreDisplay
from marlio.agents.search.goexplore.explorer import GoExplore
from marlio.video import NES_FPS, LiveViewer, VideoRecorder


def parse_level(text: str) -> tuple[int, int]:
    world, stage = (int(part) for part in text.split("-"))
    return world, stage


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="1-1", help="world-stage, e.g. 1-1 or 1-3 (default 1-1)")
    parser.add_argument("--plan", metavar="JSON", help="replay a run saved by --save-plan instead of exploring")
    parser.add_argument("--save-plan", metavar="JSON", help="where to save the buttons of the run found "
                        "(default runs/goexplore-<level>.json)")
    search = parser.add_argument_group("exploring")
    search.add_argument("--cell-size", type=int, default=16, help="pixels per cell side (default 16)")
    search.add_argument("--explore-moves", type=int, default=25,
                        help="random moves (of 4 frames) per exploration (default 25)")
    search.add_argument("--repeat", type=float, default=0.8,
                        help="chance of holding the last combo for another move (default 0.8)")
    search.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    search.add_argument("--max-iterations", type=int, default=100_000, help="give up after this many (default 100000)")
    search.add_argument("--after-clear", type=int, default=0,
                        help="keep exploring this many iterations after the flag, for a quicker way (default 0)")
    show = parser.add_argument_group("showing and recording")
    show.add_argument("--no-render", action="store_true", help="don't open a window")
    show.add_argument("--clean", action="store_true", help="with --plan: show the game only")
    show.add_argument("--record", metavar="MP4", help="also save it as a video to this path")
    show.add_argument("--no-sound", action="store_true", help="record the video without sound")
    show.add_argument("--fps", type=int, default=30, help="video frame rate (default 30)")
    show.add_argument("--teach", type=int, default=3,
                      help="iterations shown at real speed, step by step (default 3)")
    show.add_argument("--timelapse", type=int, default=300,
                      help="time-lapse: every iteration up to this one, then every (iteration / this)th "
                           "(default 300)")
    show.add_argument("--map", metavar="PNG", help="save a picture of the archive over the whole level "
                      "(default with --record: next to the video, .map.png)")
    show.add_argument("--outro", type=float, default=10.0, help="seconds to keep playing after the flag (default 10)")
    args = parser.parse_args()

    world, stage = parse_level(args.level)
    saved = PlayResult.load(args.plan) if args.plan else None
    if saved is not None:
        world, stage = saved.world, saved.stage
    game = Game(world, stage)
    drawing = not args.no_render or args.record
    viewer = None if args.no_render else LiveViewer(f"MaRLio: Go-Explore on World {world}-{stage}")
    recorder = VideoRecorder(args.record, fps=args.fps) if args.record else None
    sound = recorder is not None and not args.no_sound
    silence = np.zeros_like(game.audio()) if sound else None
    started = time.perf_counter()

    def emit(frame, audio=None, times=1):
        if viewer is not None:
            viewer.show(frame)
        if recorder is not None:
            for _ in range(times):
                recorder.add(frame, (audio if audio is not None else silence) if sound else None)

    if saved is not None and args.clean:
        def on_clean(game, info, _search):
            frame = np.repeat(np.repeat(game.screen(), 3, axis=0), 3, axis=1)
            emit(frame, game.audio())
        result = replay(game, saved, on_frame=on_clean)
        for _ in range(int(args.outro * NES_FPS) if result.cleared else 0):
            game.frame(0)
            emit(np.repeat(np.repeat(game.screen(), 3, axis=0), 3, axis=1), game.audio())
        if recorder is not None:
            recorder.close()
            print(f"saved {recorder.path} ({recorder.seconds:.1f} s)")
        return 0 if result.cleared else 1

    explorer = GoExplore(game, cell_size=args.cell_size, explore_moves=args.explore_moves,
                         repeat=args.repeat, seed=args.seed)
    display = ExploreDisplay(explorer)
    display.see(game, game.info())
    hold = int(0.9 * NES_FPS)
    teaching = {"screen": game.screen().copy()}

    def teach(it) -> bool:
        return drawing and it.number <= args.teach

    def on_go(game, it):
        display.see(game, game.info())
        if not teach(it):
            return
        n = it.number
        for _ in range(hold):
            emit(display.draw(teaching["screen"], it, f"iteration {n}: 1 CHOOSE a cell",
                              lines=["chosen at random, rarely chosen cells first"]))
        game.frame(0)                         # one frame, to see the savestate's picture
        screen = game.screen().copy()
        for _ in range(hold):
            emit(display.draw(screen, it, f"iteration {n}: 2 GO back to it",
                              banner="load its savestate",
                              lines=[(f"its savestate: {it.start.frames / 60:.1f} s into the level, "
                                      f"{len(it.start.actions)} moves")]))

    def on_frame(game, info, it):
        display.see(game, info)
        if teach(it):
            emit(display.draw(game.screen(), it, f"iteration {it.number}: 3 EXPLORE",
                              lines=["random buttons, each held for a while"]), game.audio())

    def on_iteration(it):
        if not drawing:
            if it.number % 500 == 0 or it.cleared:
                print(f"iteration {it.number}: {len(explorer.archive)} cells, furthest x {explorer.best_x}")
            return
        screen = game.screen().copy()
        teaching["screen"] = screen
        if it.number <= args.teach:
            what = (f"{len(it.new)} new cells" + (f", {len(it.better)} reached faster" if it.better else "")
                    + (". Mario died; the archive keeps what he found" if it.died else ""))
            for _ in range(int(1.5 * NES_FPS)):
                emit(display.draw(screen, it, f"iteration {it.number}: 4 UPDATE the archive", lines=[what]))
            return
        if it.number <= args.timelapse or it.number % max(1, it.number // args.timelapse) == 0 or it.cleared:
            label = "time-lapse: exploring" if not it.cleared else "FLAG REACHED"
            # The zoom follows the frontier: that's where the map grows.
            emit(display.draw(screen, it, label, banner="FLAG!" if it.cleared else None,
                              follow_x=explorer.best_x - 120),
                 times=NES_FPS // 30 if not it.cleared else NES_FPS * 2)
        if it.number % 500 == 0 or it.cleared:
            print(f"iteration {it.number}: {len(explorer.archive)} cells, furthest x {explorer.best_x}", flush=True)

    if saved is None:
        result = explorer.run(max_iterations=args.max_iterations, after_clear=args.after_clear,
                              on_iteration=on_iteration, on_frame=on_frame, on_go=on_go)
        path = Path(args.save_plan or f"runs/goexplore-{world}-{stage}.json")
        result.save(path)
        print(f"saved the buttons of the run found to {path}")
        print(f"explored {explorer.iterations:,} iterations, {len(explorer.archive):,} cells, "
              f"{explorer.frames_played:,} frames ({explorer.frames_played / NES_FPS / 60:.0f} min of game), "
              f"took {time.perf_counter() - started:.0f} s")
    else:
        result = saved

    # The run found, from the start, at real speed.
    path = []
    count = {"frames": 0}

    def on_replay(game, info, _search):
        path.append(info)
        display.see(game, info)
        if drawing:
            emit(display.draw(game.screen(), None, "the run it found", follow_x=info.x, path_override=path,
                              lines=["the buttons stored with the flag's cell, played from the start"]),
                 game.audio())
        count["frames"] += 1

    final = replay(game, result, on_frame=on_replay)
    print(f"run found: x={final.x} in {final.frames} frames ({final.frames / NES_FPS:.1f} s of game)"
          + (", LEVEL CLEARED" if final.cleared else ", not cleared"))
    if final.cleared and drawing:
        for _ in range(int(args.outro * NES_FPS)):
            game.frame(0)
            info = game.info()
            display.see(game, info)
            emit(display.draw(game.screen(), None, "the run it found", banner="CLEARED!", follow_x=info.x,
                              path_override=path), game.audio())

    map_path = args.map or (str(Path(args.record).with_suffix(".map.png")) if args.record else None)
    if map_path:
        Path(map_path).parent.mkdir(parents=True, exist_ok=True)
        display.map_image(path).save(map_path)
        print(f"saved the archive map to {map_path}")
    if viewer is not None:
        viewer.close()
    if recorder is not None:
        recorder.close()
        print(f"saved {recorder.path} ({recorder.seconds:.1f} s at {recorder.fps} fps"
              + (", with sound)" if sound else ")"))
    return 0 if final.cleared else 1


if __name__ == "__main__":
    raise SystemExit(main())
