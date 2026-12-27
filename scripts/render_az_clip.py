"""Replay an AlphaZero test game as a video, with what the network thinks beside it.

    python scripts/render_az_clip.py trained/az-selfplay-tests/rounds/round_06_1-1_sims32_delay0.json \\
        --net trained/az-selfplay-rounds/net_round_06.json --title "Self-play round 6 of 12" \\
        --subtitle "network + 32 simulations" --record clips/r06-1-1.mp4

The game is replayed from its saved buttons (the emulator is deterministic,
so it is the same game), and at every move the network is shown the same
input it had then: its policy bars, its value, and its 13x13 view
(``marlio/agents/alphazero/display.py``). ``--clean`` records the game only.
With sound; after the flag the game keeps playing for ``--outro`` seconds.
"""

import argparse
from pathlib import Path

import numpy as np

from marlio.agents.alphazero import features
from marlio.agents.alphazero.display import NetworkDisplay
from marlio.agents.alphazero.network import load_net
from marlio.agents.search.astar.agent import PlayResult
from marlio.agents.search.game import Game
from marlio.video import NES_FPS, VideoRecorder


def render(plan_path: str, net_spec: str | None, out: str, title: str, subtitle: str, clean: bool = False,
           outro: float = 10.0, scale: int = 3, game: Game | None = None, recorder: VideoRecorder | None = None,
           card: float = 0.0) -> dict:
    """Render one game into ``recorder`` (or a new .mp4 at ``out``). Returns what happened."""
    plan = PlayResult.load(plan_path)
    own_game = game is None
    if own_game:
        game = Game(plan.world, plan.stage)
    game.load(game.start)
    net = load_net(net_spec) if net_spec else None
    display = NetworkDisplay(scale, title, subtitle)
    own_recorder = recorder is None
    if own_recorder:
        recorder = VideoRecorder(out, fps=30)

    def emit(x=None, policy=None, value=None, played=None, lines=(), banner=None, silent=False):
        screen = game.screen()
        if clean:
            frame = np.repeat(np.repeat(screen, scale, axis=0), scale, axis=1)
        else:
            frame = display.draw(screen, x, policy, value, played, lines, banner)
        audio = game.audio()
        recorder.add(frame, np.zeros_like(audio) if silent else audio)

    if card:      # a title card: the first frame, frozen, silent
        for _ in range(int(card * NES_FPS)):
            emit(lines=[f"World {plan.world}-{plan.stage}"], banner=title, silent=True)

    history = features.push(None, game.ram)
    outcome, best_x, frames = "ran out", 0, 0
    x = policy = value = None
    for action in plan.actions:
        ram = game.ram
        x = features.encode(history, ram)
        policy, value = net.predict(x) if net is not None else (None, None)
        over = False
        for _ in range(plan.frames_per_action):
            game.frame(action)
            frames += 1
            info = game.info()
            best_x = max(best_x, info.x)
            emit(x, policy, value, action, [f"World {plan.world}-{plan.stage}   x {info.x}",
                                            f"{frames / NES_FPS:.1f} s of game"])
            if info.dead or info.cleared:
                outcome, over = ("died" if info.dead else "cleared"), True
                break
        if over:
            break
        history = features.push(history, game.ram)
    if outcome == "ran out" and plan.died:
        outcome = "died"
    banner = {"cleared": "CLEARED!", "died": "DIED"}.get(outcome, "STUCK: no progress for 10 s")
    lines = [f"World {plan.world}-{plan.stage}   x {best_x}", f"{frames / NES_FPS:.1f} s of game"]
    for _ in range(int((outro if outcome == "cleared" else 2.0) * NES_FPS)):
        game.frame(0)
        emit(x, policy, value, None, lines, banner)
    if own_recorder:
        recorder.close()
    if own_game:
        game.close()
    return {"outcome": outcome, "x": best_x, "game_seconds": round(frames / NES_FPS, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", help="a saved test game (.json)")
    parser.add_argument("--net", help="the network that played it (for the panel)")
    parser.add_argument("--title", default="AlphaZero")
    parser.add_argument("--subtitle", default="")
    parser.add_argument("--record", required=True, help="the .mp4 to write")
    parser.add_argument("--clean", action="store_true", help="the game only, no panel")
    parser.add_argument("--outro", type=float, default=10.0)
    args = parser.parse_args()
    result = render(args.plan, args.net, args.record, args.title, args.subtitle, args.clean, args.outro)
    print(f"{args.record}: {result}")


if __name__ == "__main__":
    main()
