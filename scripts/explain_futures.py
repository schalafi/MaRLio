"""A* explained for everyone: futures, f = g + h, and going back. A video with captions.

    python scripts/explain_futures.py                        # both scenes in one video
    python scripts/explain_futures.py --scene goomba --record videos/futures-goomba.mp4

Two moments of World 1-1, each searched by the real A* planner with
half-second steps (so the six futures look different):

* ``goomba``: before the first Goomba. Taught slowly: each choice leads to
  another future, each future is scored with f = g + h, the smallest f is
  explored next. One future dies, two are the same state and merge.
* ``pipe``: before a pipe. Quicker, and it slows down every time A* goes
  back to a future it had set aside, because that one now has the smallest f.

Each scene ends with Mario playing the plan for real, with sound. See
``marlio/agents/search/futures.py``.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from marlio.agents.search.astar.agent import PlayResult
from marlio.agents.search.astar.planner import AStarPlanner
from marlio.agents.search.display import BACKGROUND, DIM, TEXT, _font
from marlio.agents.search.futures import PLAIN, FuturesExplainer
from marlio.agents.search.game import Game
from marlio.video import NES_FPS, VideoRecorder

SCENES = {
    # name: (Mario's x to start from, goal distance ahead in px, title)
    "goomba": (250, 200, "Mario meets the first Goomba"),
    "pipe": (560, 250, "A pipe is in the way"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", choices=[*SCENES, "both"], default="both")
    parser.add_argument("--step-frames", type=int, default=30, help="frames each choice is held (default 30 = 0.5 s)")
    parser.add_argument("--plan", default="trained/astar-1-1.json", help="a saved run, played to reach each moment")
    parser.add_argument("--outro", type=float, default=4, help="seconds of play after each plan (default 4)")
    parser.add_argument("--record", default="videos/futures.mp4", metavar="MP4")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    run = PlayResult.load(args.plan)
    game = Game(run.world, run.stage)
    recorder = VideoRecorder(args.record, fps=args.fps)
    silence = np.zeros((round(game.audio_rate / 60.0988), 2), np.int16)
    repeat = NES_FPS // args.fps
    names = list(SCENES) if args.scene == "both" else [args.scene]

    def hold(frame, seconds):
        for _ in range(max(1, round(seconds * args.fps))):
            for _ in range(repeat):
                recorder.add(frame, silence)

    for number, name in enumerate(names):
        at_x, horizon, title = SCENES[name]
        game.load(game.start)
        for action in run.actions:
            game.step(action, run.frames_per_action)
            if game.info().x >= at_x:
                break
        state, screen = game.save(), game.screen()
        planner = AStarPlanner(game, budget=3000, weight=1.0, frames_per_action=args.step_frames, horizon=horizon)
        result = planner.search(state)
        if not result.reached_goal:
            raise SystemExit(f"scene {name}: no way to the goal found")
        ex = FuturesExplainer(game, result, screen, args.step_frames, title)
        print(f"{name}: x {result.root.info.x}, {len(ex.steps)} steps, {len(result.nodes) - 1} futures, "
              f"plan {len(result.best.path())} choices")
        hold(title_card(ex.size, title, number + 1, len(names)), 2.5)
        if name == "goomba":
            teach(ex, hold, args.record)
        else:
            backtracks(ex, hold)
        last = len(ex.steps) - 1
        final = ex.frame(last, best=True, plan=True, caption="Found a way to the goal!",
                         sub="The white line in the tree: the futures that lead there.")
        hold(final, 4)
        Image.fromarray(final).save(Path(args.record).with_name(f"{Path(args.record).stem}-{name}.png"))
        outro(game, ex, state, result, args, recorder)
    recorder.close()
    print(f"saved {args.record} ({recorder.seconds:.0f} s)")


def title_card(size, title, number, total) -> np.ndarray:
    s = size[0] / 1920
    image = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((size[0] / 2, size[1] / 2 - 40 * s), title, font=_font(int(64 * s)), fill=TEXT, anchor="mm")
    draw.text((size[0] / 2, size[1] / 2 + 40 * s), "How does A* decide what Mario does next?",
              font=_font(int(30 * s)), fill=DIM, anchor="mm")
    if total > 1:
        draw.text((size[0] / 2, size[1] - 60 * s), f"scene {number} of {total}", font=_font(int(22 * s)), fill=DIM,
                  anchor="mm")
    return np.asarray(image)


def verdict(kid) -> str:
    name = PLAIN[kid.action]
    if kid.status == "dead":
        return f"{name}: in this future Mario dies, so A* throws it away."
    if kid.status == "duplicate":
        return f"{name}: this future is the same state as another one, so they merge."
    return f"{name}: another future, another state of the game."


def teach(ex: FuturesExplainer, hold, record) -> None:
    """The first step slowly, the idea one piece at a time; the rest at a walk."""
    step = ex.steps[0]
    hold(ex.frame(0, shown=0, caption="Mario has a choice.",
                  sub="6 button combos. Before pressing anything, A* imagines what each one would do."), 3.5)
    for i, kid in enumerate(step.children):
        hold(ex.frame(0, shown=i + 1, numbers=False, caption="Each choice leads to another future.",
                      sub=verdict(kid)), 1.6)
    for t in np.linspace(0, 1, 60):
        frame = ex.frame(0, grow=float(t), caption="Score each future: f = g + h",
                         sub="g (orange): time spent to get there.   h (blue): time still needed, at best.")
        hold(frame, 3 / 60)
    hold(frame, 3.5)
    picture = ex.frame(0, best=True, caption="Explore the smallest f first.",
                       sub="Shortest bar = the future that looks closest to the goal, counting time already spent.")
    hold(picture, 4)
    Image.fromarray(picture).save(Path(record).with_name(f"{Path(record).stem}-score.png"))
    slow_steps(ex, hold, first=1, slow_backs=1, always=2)


def backtracks(ex: FuturesExplainer, hold) -> None:
    slow_steps(ex, hold, first=0, slow_backs=2, always=1)


def went_back(ex: FuturesExplainer, k: int) -> bool:
    return k > 0 and ex.steps[k].node.parent is not ex.steps[k - 1].node


def slow_steps(ex: FuturesExplainer, hold, first: int, slow_backs: int, always: int) -> None:
    """Steps from ``first``: the first ``always`` and the first ``slow_backs`` go-backs slowly, the rest quickly."""
    backs = 0
    for k in range(first, len(ex.steps)):
        back = went_back(ex, k)
        backs += back
        walk(ex, hold, k, slow=k < first + always or (back and backs <= slow_backs))


def walk(ex: FuturesExplainer, hold, k: int, slow: bool) -> None:
    step = ex.steps[k]
    back = went_back(ex, k)
    if k == 0:
        caption, sub = "Again: imagine, score, pick the smallest f.", ""
    elif back:
        caption = "Go back: a waiting future now has the smallest f."
        sub = "A* keeps every future it set aside, and always explores the smallest f of all of them."
    else:
        caption, sub = "Follow the best future, and imagine again.", ""
    hold(ex.frame(k, shown=0, caption=caption, sub=sub), 2.5 if slow else 0.8)
    per = 0.45 if slow else 0.15
    for i in range(len(step.children)):
        hold(ex.frame(k, shown=i + 1, caption=caption, sub=sub), per)
    hold(ex.frame(k, best=True, caption=caption, sub=sub), 2.0 if slow else 0.8)


def outro(game: Game, ex: FuturesExplainer, state: bytes, result, args, recorder) -> None:
    """Mario plays the plan for real, with sound, and keeps going a few seconds."""
    game.load(state)
    last = len(ex.steps) - 1
    frame = [None]

    def play(action, frames, caption):
        for _ in range(frames):
            game.frame(action)
            if recorder.frames_seen % recorder.keep_every == 0:
                frame[0] = ex.frame(last, best=True, plan=True, caption=caption, live=game.screen())
            recorder.add(frame[0], game.audio())
            if game.info().dead or game.info().cleared:
                return False
        return True

    for action in result.plan():
        if not play(action, args.step_frames, "Now Mario plays it for real."):
            return
    planner = AStarPlanner(game)
    plan: list[int] = []
    for _ in range(int(args.outro * NES_FPS / 4)):
        now = game.save()
        plan = planner.search(now, seed=plan).plan() or [0]
        game.load(now)
        if not play(plan[0], 4, "And A* keeps doing this before every move."):
            return
        plan = plan[1:]


if __name__ == "__main__":
    main()
