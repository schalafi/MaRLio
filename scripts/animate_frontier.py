"""Watch A* expand its frontier, one step at a time, with every number in pixels.

    python scripts/animate_frontier.py                     # 1-1, in front of the tall pipe
    python scripts/animate_frontier.py --at-x 300 --slow 5 --record videos/frontier-300.mp4

Mario is played to ``--at-x`` with a saved A* run (``--plan``), then one
weighted A* search runs from that moment. The video replays it: the first
``--slow`` steps in full (pop the smallest f, try the 6 combos one by one,
push the survivors into the queue), the next ``--medium`` steps quicker,
then the rest sped up until the goal. At the end Mario plays the plan for
real, with sound, and keeps going for a few seconds with A* re-planning
every move. A picture of one step (``.png``) is saved next to the video.
See ``marlio/agents/search/frontier.py``.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from marlio.agents.search.actions import ACTION_NAMES as names
from marlio.agents.search.astar.agent import PlayResult
from marlio.agents.search.astar.planner import AStarPlanner
from marlio.agents.search.frontier import FrontierAnimation
from marlio.agents.search.game import Game
from marlio.video import NES_FPS, VideoRecorder


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", default="trained/astar-1-1.json", help="a saved run, played to reach the moment")
    parser.add_argument("--at-x", type=int, default=690, help="search from the first moment Mario reaches this x")
    parser.add_argument("--weight", type=float, default=2.0, help="w in f = g + w h (default 2, as we play)")
    parser.add_argument("--slow", type=int, default=7, help="steps shown in full (default 7)")
    parser.add_argument("--medium", type=int, default=25, help="steps shown quicker after those (default 25)")
    parser.add_argument("--child-seconds", type=float, default=0.9, help="time on each child in the slow steps")
    parser.add_argument("--fast-seconds", type=float, default=9, help="time for all the remaining steps")
    parser.add_argument("--outro", type=float, default=7, help="seconds of play after the plan (default 7)")
    parser.add_argument("--where", default=", before the tall pipe", help="words after 'Mario is at x N' in the intro")
    parser.add_argument("--record", default="videos/frontier-1-1.mp4", metavar="MP4")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    run = PlayResult.load(args.plan)
    game = Game(run.world, run.stage)
    game.load(game.start)
    for action in run.actions:
        game.step(action, run.frames_per_action)
        if game.info().x >= args.at_x:
            break
    info = game.info()
    state, screen = game.save(), game.screen()
    planner = AStarPlanner(game, budget=20000, weight=args.weight)
    result = planner.search(state)
    if not result.reached_goal:
        raise SystemExit("this search didn't reach the goal; try another --at-x")
    w = f"{args.weight:g}"
    anim = FrontierAnimation(result, screen, info.screen_left, args.weight,
                             f"A* expanding its frontier: World {run.world}-{run.stage}, Mario at x {info.x}")
    steps = anim.steps
    print(f"x {info.x}, goal x {result.goal_x}: {len(steps)} steps, {len(result.nodes) - 1} nodes made")

    recorder = VideoRecorder(args.record, fps=args.fps)
    silence = np.zeros((round(game.audio_rate / 60.0988), 2), np.int16)
    repeat = NES_FPS // args.fps

    def hold(frame, seconds):
        for _ in range(max(1, round(seconds * args.fps))):
            for _ in range(repeat):
                recorder.add(frame, silence)

    def child_text(step, kid):
        g, h = anim.g(kid), anim.h(kid)
        head = f"{names[kid.action]}: Mario ends at x {kid.info.x} ({kid.info.x - step.node.info.x:+d})."
        if kid.status == "dead":
            return f"{head}  Mario dies -> pruned, never queued."
        if kid.status == "duplicate":
            return f"{head}  Same spot and speed as a node we have, not cheaper -> duplicate, dropped."
        f = anim.f(kid)
        if kid.status == "goal":
            return f"{head}  Past the goal line and still alive -> GOAL! The search stops."
        return f"{head}  g = {g}, h = {h}, f = {g} + {w}·{h} = {f} -> into the queue as {anim.name(kid)}."

    # Intro.
    hold(anim.frame(None, narration=f"Mario is at x {info.x}{args.where}. Goal: get past the dashed line "
                                    f"(x {result.goal_x}). f = g + {w}h, all in pixels."), 5)
    picture = None
    # The first steps, in full.
    for step in steps[:args.slow]:
        node = step.node
        hold(anim.frame(step.index, "pop", narration=f"Step {step.index + 1}: pop the smallest f from the queue: "
                                                     f"{anim.name(node)}, f = {anim.f(node)}. Load its savestate."), 2.2)
        for i, kid in enumerate(step.children):
            frame = anim.frame(step.index, "child", i + 1, narration=child_text(step, kid))
            hold(frame, args.child_seconds * (1.6 if i == 0 and step.index == 0 else 1))
            if step.index == 1 and i == len(step.children) - 1:
                picture = frame
        new = sum(1 for kid in step.children if kid.status in ("open", "expanded"))
        text = (f"{new} new node{'s' if new != 1 else ''} join the queue, which stays sorted by f. "
                f"Then the loop starts again." if new else
                "Nothing new this time: every child was a duplicate or died. On to the next smallest f.")
        hold(anim.frame(step.index, "push", narration=text), 2.2)
    # Quicker.
    end_medium = min(len(steps), args.slow + args.medium)
    for step in steps[args.slow:end_medium]:
        hold(anim.frame(step.index, "push", narration=f"Faster now, the same loop: pop {anim.name(step.node)} "
                                                      f"(f = {anim.f(step.node)}), try 6 combos, push the survivors."),
             0.6)
    # The rest, sped up.
    rest = steps[end_medium:]
    if rest:
        count = max(1, round(args.fast_seconds * args.fps))
        shown = sorted({rest[min(len(rest) - 1, int(i * len(rest) / count))].index for i in range(count)})
        for k in shown:
            frame = anim.frame(k, "push", narration=f"Sped up: step {k + 1} of {len(steps)}, the same loop until a "
                                                    f"child reaches the goal.")
            hold(frame, args.fast_seconds / len(shown))
    # Found.
    best = result.best
    statuses = [node.status for node in result.nodes[1:]]
    final = anim.frame(len(steps) - 1, "push", plan=True,
                       narration=f"Goal after {len(steps)} steps: {len(statuses):,} nodes made, "
                                 f"{statuses.count('duplicate'):,} duplicates, {statuses.count('dead')} died. "
                                 f"Plan: {len(best.path())} moves = {int(best.g)} frames (g = {anim.g(best)}).")
    hold(final, 6)
    Image.fromarray(final).save(Path(args.record).with_suffix(".png"))
    if picture is not None:
        Image.fromarray(picture).save(Path(args.record).with_name(Path(args.record).stem + "-step2.png"))

    # Outro: the plan for real, with sound, then A* playing on.
    game.load(state)

    last = [final]

    def play(action, text):
        for _ in range(run.frames_per_action):
            game.frame(action)
            if recorder.frames_seen % recorder.keep_every == 0:   # only draw the frames the video keeps
                last[0] = anim.frame(len(steps) - 1, "push", live=game.screen(), narration=text, counters=False,
                                     plan=True)
            recorder.add(last[0], game.audio())
            if game.info().dead or game.info().cleared:
                return False
        return True

    for action in result.plan():
        play(action, "Playing the plan for real.")
    plan: list[int] = []
    for _ in range(int(args.outro * NES_FPS / run.frames_per_action)):
        now = game.save()
        search = planner.search(now, seed=plan)
        plan = search.plan() or [0]
        game.load(now)
        if not play(plan[0], "And on: A* searches again before every move (every 4 frames)."):
            break
        plan = plan[1:]
    recorder.close()
    print(f"saved {args.record} ({recorder.seconds:.0f} s) and .png")


if __name__ == "__main__":
    main()
