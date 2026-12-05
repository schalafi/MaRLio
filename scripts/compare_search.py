"""Uninformed search vs A*: five searches from the same moment, growing side by side.

    python scripts/compare_search.py                       # 1-1, in front of the tall pipe
    python scripts/compare_search.py --at-x 300            # another moment of 1-1
    python scripts/compare_search.py --record videos/compare-1-1.mp4

Mario is played to ``--at-x`` with the saved A* run (``--plan``), then
breadth-first, uniform-cost, greedy best-first, A* and weighted A* each
search from that exact moment, with the same budget of futures. The video
grows the five trees together, one expansion at a time for everyone, so
you can see which strategy wastes effort and which goes straight to the
goal. A picture of the end (``.png``) and a results table (``.md``) are
saved next to the video. See ``marlio/agents/search/astar/concepts.md``.
"""

import argparse
import time
from pathlib import Path

from PIL import Image

from marlio.agents.search.astar.agent import PlayResult
from marlio.agents.search.compare import ComparisonVideo, results_table, run_strategies
from marlio.agents.search.game import Game
from marlio.video import VideoRecorder


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", default="trained/astar-1-1.json",
                        help="a saved run, played to reach the moment (default trained/astar-1-1.json)")
    parser.add_argument("--at-x", type=int, default=690,
                        help="search from the first moment Mario reaches this x (default 690: the tall pipe)")
    parser.add_argument("--budget", type=int, default=20000, help="futures each search may make (default 20000)")
    parser.add_argument("--record", default="videos/compare-search.mp4", metavar="MP4",
                        help="the video to save (default videos/compare-search.mp4)")
    parser.add_argument("--seconds", type=float, default=24, help="how long the trees grow (default 24)")
    parser.add_argument("--hold", type=float, default=6, help="seconds to hold the final picture (default 6)")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    plan = PlayResult.load(args.plan)
    game = Game(plan.world, plan.stage)
    game.load(game.start)
    for action in plan.actions:
        game.step(action, plan.frames_per_action)
        if game.info().x >= args.at_x:
            break
    info = game.info()
    state, screen = game.save(), game.screen()
    print(f"World {plan.world}-{plan.stage}, Mario at x {info.x}: searching with a budget of {args.budget:,}")

    def report(run):
        print(f"  {run.strategy.title:26s} {'found' if run.found else 'NOT found':9s} grown {run.result.expanded:6,}"
              f"  made {run.made:7,}" + (f"  plan {run.plan_frames} frames" if run.found else ""), flush=True)

    started = time.perf_counter()
    runs = run_strategies(game, state, args.budget, on_done=report)
    print(f"searched in {time.perf_counter() - started:.0f} s")

    video = ComparisonVideo(runs, screen, info.screen_left, info.x, runs[0].result.goal_x,
                            f"Same moment, five searches: World {plan.world}-{plan.stage}, x {info.x}",
                            args.budget)
    recorder = VideoRecorder(args.record, fps=args.fps)
    steps = video.steps(args.seconds, args.fps)
    for step in steps:
        frame = video.frame(step)
        for _ in range(60 // args.fps):  # VideoRecorder keeps 1 game frame in 60/fps
            recorder.add(frame)
    last = video.frame(video.max_step)
    for _ in range(int(args.hold * 60)):
        recorder.add(last)
    recorder.close()
    Image.fromarray(last).save(Path(args.record).with_suffix(".png"))
    table = results_table(runs)
    Path(args.record).with_suffix(".md").write_text(
        f"World {plan.world}-{plan.stage}, Mario at x {info.x}, goal x {runs[0].result.goal_x}, "
        f"budget {args.budget:,} futures each.\n\n{table}\n")
    print(table)
    print(f"saved {args.record}, .png and .md")


if __name__ == "__main__":
    main()
