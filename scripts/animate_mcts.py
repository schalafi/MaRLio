"""Watch MCTS think: one search, slowed down to its four steps (select, expand, roll out, back up).

    python scripts/animate_mcts.py                       # 1-1, between the pipes
    python scripts/animate_mcts.py --at-x 200 --record videos/mcts-steps-200.mp4

Mario is played to ``--at-x`` with a saved run (``--plan``), then one MCTS
search runs from that moment. The video replays it: the simulations in
``--full`` in full (the rollout plays as the real game), the ones in
``--medium`` quicker, the rest sped up. Then MCTS plays its most-visited
move, and the game goes on for real, with sound, searching before every
move. A still of one simulation (``.png``) is saved next to the video.
See ``marlio/agents/search/mcts/animation.py``.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from marlio.agents.search.astar.agent import PlayResult
from marlio.agents.search.game import Game
from marlio.agents.search.mcts.animation import NAMES, MCTSAnimation, record_search
from marlio.agents.search.mcts.planner import MCTSPlanner
from marlio.video import NES_FPS, VideoRecorder


def ranges(text: str) -> set[int]:
    """"1-2,7-9" -> {1, 2, 7, 8, 9} (simulation numbers from 1)."""
    out = set()
    for part in text.split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", default="trained/mcts-1-1.json", help="a saved run, played to reach the moment")
    parser.add_argument("--at-x", type=int, default=620, help="search from the first moment Mario reaches this x")
    parser.add_argument("--simulations", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full", default="1-2,7-9", help="simulations shown in full (default 1-2,7-9)")
    parser.add_argument("--medium", default="3-6,10-12", help="simulations shown quicker (default 3-6,10-12)")
    parser.add_argument("--fast-seconds", type=float, default=8, help="time for all the other simulations")
    parser.add_argument("--outro", type=float, default=6, help="seconds of play after the decision (default 6)")
    parser.add_argument("--where", default=", between the pipes", help="words after 'Mario is at x N'")
    parser.add_argument("--record", default="videos/mcts-steps-1-1.mp4", metavar="MP4")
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
    full, medium = ranges(args.full), ranges(args.medium)
    planner = MCTSPlanner(game, simulations=args.simulations, horizon=args.horizon, seed=args.seed, graft=False)
    result, sims = record_search(planner, state, keep_frames=max(full, default=0))
    anim = MCTSAnimation(result, sims, screen, info.screen_left,
                         f"MCTS, one search slowed down: World {run.world}-{run.stage}, Mario at x {info.x}",
                         args.horizon)
    root_x = info.x
    print(f"x {info.x}: {len(sims)} simulations, {len(result.nodes)} nodes")

    recorder = VideoRecorder(args.record, fps=args.fps)
    silence = np.zeros((round(game.audio_rate / 60.0988), 2), np.int16)
    repeat = NES_FPS // args.fps

    def hold(frame, seconds):
        for _ in range(max(1, round(seconds * args.fps))):
            for _ in range(repeat):
                recorder.add(frame, silence)

    def animate(seconds, draw):
        count = max(1, round(seconds * args.fps))
        for i in range(count):
            hold(draw((i + 1) / count), 1 / args.fps)

    def texts(sim):
        k = sim.index
        if not sim.root_ucb:
            select = ("Select: start at the root (the game now). It still has moves never tried, "
                      "so there is nothing to choose yet.")
        else:
            pick, q, bonus = max(sim.root_ucb, key=lambda item: item[1] + item[2])
            deeper = len(sim.path) - 2
            select = (f"Select: pick the move with the highest UCB = how good + bonus: {NAMES[pick.action]} "
                      f"({q:.2f} + {bonus:.2f})" + (f", then {deeper} more step{'s' * (deeper > 1)} down the tree."
                                                     if deeper > 0 else "."))
        leaf = sim.leaf
        if sim.expanded:
            expand = f"Expand: try a move never tried from here, {NAMES[leaf.action]}, for 4 frames. A new node."
            if leaf.status == "dead":
                expand += " Mario dies: a dead end, never visited again."
        else:
            expand = "Nothing new to try below here: score this node again."
        if leaf.terminal:
            roll = "No rollout: the game is over in this node."
        else:
            roll = (f"Roll out: play on with random running jumps, {len(sim.rollout)} moves "
                    f"({len(sim.rollout) * 4 / 60:.1f} s) ... "
                    + (f"Mario dies at x {sim.end_x}." if sim.died else f"Mario reaches x {sim.end_x}."))
        progress = sim.end_x - root_x
        score = (f"Back up: score {progress:+d} px" + (" - 400 for dying" if sim.died else "")
                 + f" = {sim.score - root_x:+.0f}. Every node on the path: visits +1, keep the best score.")
        return select, expand, roll, score
        del k

    # Intro.
    hold(anim.frame(-1, "done", f"Mario is at x {info.x}{args.where}. MCTS will run {len(sims)} simulations, "
                                "each in 4 steps, then play its most-visited move."), 5)
    still = None
    for sim in sims:
        k = sim.index
        number = k + 1
        select, expand, roll, back = texts(sim)
        chain = sim.path + ([sim.leaf] if sim.expanded else [])
        if number in full:
            hold(anim.frame(k, "select", select), 3.2 if sim.root_ucb else 2.4)
            animate(1.6, lambda t: anim.frame(k, "expand", expand, t=t))
            if sim.frames:
                for i, picture in enumerate(sim.frames):
                    upto = min(len(sim.trail), 2 * (i + 1))
                    frame = anim.frame(k, "roll out", roll.split(" ... ")[0] + " ...", t=upto / len(sim.trail),
                                       live=picture, rollout_upto=upto)
                    hold(frame, 2 / NES_FPS * 1.5)       # 1.5 x slower than the game
            hold(anim.frame(k, "roll out", roll, t=1.0), 1.8)
            for b in range(1, len(chain) + 1):
                frame = anim.frame(k, "back up", back, backed=b)
                hold(frame, 0.6)
            hold(anim.frame(k, "back up", back, backed=len(chain)), 1.6)
            if still is None and sim.root_ucb:
                still = anim.frame(k, "select", select)
        elif number in medium:
            hold(anim.frame(k, "select", select), 0.9)
            hold(anim.frame(k, "expand", expand, t=1.0), 0.6)
            hold(anim.frame(k, "roll out", roll, t=1.0), 0.9)
            hold(anim.frame(k, "back up", back, backed=len(chain)), 0.7)
    # The others, sped up (only the ones not shown above).
    rest = [sim for sim in sims if sim.index + 1 not in full | medium]
    for sim in rest:
        hold(anim.frame(sim.index, "done", "Sped up: the same 4 steps for every simulation."),
             args.fast_seconds / max(1, len(rest)))
    last = len(sims) - 1
    move = anim._decision()
    decision = anim.frame(last, "done", f"Done: play the most-visited move, {NAMES[move.action]} "
                                        f"({move.visits} of {len(sims)} visits). Then search again.", decision=True)
    hold(decision, 6)
    Image.fromarray(decision).save(Path(args.record).with_suffix(".png"))
    if still is not None:
        Image.fromarray(still).save(Path(args.record).with_name(Path(args.record).stem + "-select.png"))

    # Outro: MCTS plays on for real, with sound.
    game.load(state)
    play = MCTSPlanner(game, simulations=args.simulations, horizon=args.horizon, seed=args.seed)
    shown = [decision]
    for _ in range(int(args.outro * NES_FPS / run.frames_per_action)):
        now = game.save()
        search = play.search(now)
        action = play.move(search)
        game.load(now)
        for _ in range(run.frames_per_action):
            game.frame(action)
            if recorder.frames_seen % recorder.keep_every == 0:
                shown[0] = anim.frame(last, "done", "And on: 50 simulations before every move (every 4 frames).",
                                      live=game.screen())
            recorder.add(shown[0], game.audio())
        if game.info().dead or game.info().cleared:
            break
        play.advance(action, game.save())
    recorder.close()
    print(f"saved {args.record} ({recorder.seconds:.0f} s) and .png")


if __name__ == "__main__":
    main()
