"""Drawing what the AlphaZero network thinks, next to the game.

Every move of a replayed game, the network gets the same input it had
when the game was played (``features.encode``) and the panel shows:

* **What it sees**: the newest of its four 13x13 grids (blocks white,
  enemies red, Mario's cell outlined), the clip of the moves before it as
  three small grids, and the 12 numbers about Mario.
* **Which move?**: the network's policy, one bar per combo. The move that
  was really played is marked; with search on, it is the search's pick, which
  can differ from the network's favourite (that's the search correcting it).
* **Progress to come**: the network's value, in pixels: how far it expects
  Mario still to get in the next ~7 s (negative: it expects him to die).

Same dark style as the search videos (``marlio/agents/search/display.py``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from marlio.agents.alphazero import features
from marlio.agents.search.actions import ACTION_NAMES
from marlio.agents.search.display import BACKGROUND, DIM, PLAN, TEXT, _font
from marlio.inputs import GRID_SIZE

SOLID_CELL = (225, 225, 225)
ENEMY_CELL = (235, 70, 55)
EMPTY_CELL = (40, 40, 52)
BAR = (90, 140, 255)
GOOD, BAD = (40, 210, 90), (235, 55, 45)
VALUE_RANGE = 800.0        # px; the value bar is full at this much progress to come


class NetworkDisplay:
    """One video frame: the game on the left, the network's thoughts on the right."""

    def __init__(self, scale: int = 3, title: str = "AlphaZero", subtitle: str = ""):
        self.scale = scale
        self.title, self.subtitle = title, subtitle
        self.game_size = (240 * scale, 224 * scale)
        self.panel_width = 180 * scale
        self.size = (self.game_size[0] + self.panel_width, self.game_size[1])
        self.font, self.small, self.big = _font(6 * scale), _font(5 * scale), _font(8 * scale)
        self._panel_key, self._panel = None, None

    def draw(self, screen: np.ndarray, x: np.ndarray | None, policy: np.ndarray | None, value: float | None,
             played: int | None, lines: Sequence[str] = (), banner: str | None = None) -> np.ndarray:
        frame = Image.new("RGB", self.size, BACKGROUND)
        game = Image.fromarray(screen).resize(self.game_size, Image.Resampling.NEAREST)
        if banner:
            s = self.scale
            draw = ImageDraw.Draw(game, "RGBA")
            width = draw.textlength(banner, font=self.big)
            box = [(self.game_size[0] - width) / 2 - 4 * s, 36 * s, (self.game_size[0] + width) / 2 + 4 * s, 50 * s]
            draw.rectangle(box, fill=(0, 0, 0, 190))
            draw.text((self.game_size[0] / 2, 43 * s), banner, font=self.big, fill=TEXT, anchor="mm")
        frame.paste(game, (0, 0))
        key = (None if x is None else x.tobytes(), played, tuple(lines))
        if key != self._panel_key:
            self._panel_key, self._panel = key, self._draw_panel(x, policy, value, played, lines)
        frame.paste(self._panel, (self.game_size[0], 0))
        return np.asarray(frame)

    def _grid(self, draw, grid: np.ndarray, left: float, top: float, cell: float, mario: bool) -> None:
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                value = grid[row, col]
                colour = SOLID_CELL if value > 0 else ENEMY_CELL if value < 0 else EMPTY_CELL
                x0, y0 = left + col * cell, top + row * cell
                draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=colour)
        if mario:
            c = GRID_SIZE // 2
            draw.rectangle([left + c * cell - 1, top + c * cell - 1, left + (c + 1) * cell, top + (c + 1) * cell],
                           outline=PLAN, width=max(1, self.scale // 2 + 1))

    def _draw_panel(self, x, policy, value, played, lines) -> Image.Image:
        s = self.scale
        width, height = self.panel_width, self.game_size[1]
        image = Image.new("RGB", (width, height), BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((6 * s, 4 * s), self.title, font=self.font, fill=TEXT)
        if self.subtitle:
            draw.text((6 * s, 12 * s), self.subtitle, font=self.small, fill=DIM)
        y = 22 * s
        if x is not None:
            draw.text((6 * s, y), "what it sees", font=self.small, fill=DIM)
            grids = x[:features.FRAMES_STACKED * features.GRID_CELLS].reshape(features.FRAMES_STACKED, GRID_SIZE, GRID_SIZE)
            cell = 5 * s
            self._grid(draw, grids[-1], 6 * s, y + 7 * s, cell, mario=True)
            small = 2 * s
            for i in range(features.FRAMES_STACKED - 1):
                self._grid(draw, grids[i], 76 * s + i * (small * GRID_SIZE + 3 * s), y + 7 * s, small, mario=False)
            draw.text((76 * s, y + 7 * s + small * GRID_SIZE + 2 * s), "the 3 moves before", font=self.small, fill=DIM)
            numbers = dict(zip(features.NUMBER_NAMES, x[features.FRAMES_STACKED * features.GRID_CELLS:]))
            facts = [f"speed {numbers['x_speed']:+.2f}", "on ground" if numbers["on_ground"] else "in the air",
                     "A held" if numbers["a_held"] else "A free"]
            for i, fact in enumerate(facts):
                draw.text((76 * s, y + 42 * s + 7 * i * s), fact, font=self.small, fill=TEXT)
            y += 7 * s + cell * GRID_SIZE + 6 * s
        if policy is not None:
            draw.text((6 * s, y), "which move? (the network's policy)", font=self.small, fill=DIM)
            y += 8 * s
            bar_left, bar_right = 70 * s, width - 22 * s
            for prob, action in zip(policy, ACTION_NAMES):
                is_played = action == played
                draw.text((6 * s, y), ACTION_NAMES[action], font=self.small, fill=PLAN if is_played else TEXT)
                draw.rectangle([bar_left, y + s, bar_right, y + 5 * s], fill=EMPTY_CELL)
                draw.rectangle([bar_left, y + s, bar_left + (bar_right - bar_left) * float(prob), y + 5 * s],
                               fill=PLAN if is_played else BAR)
                draw.text((width - 4 * s, y), f"{prob:.0%}", font=self.small, fill=DIM, anchor="ra")
                y += 7 * s
            draw.text((6 * s, y), "yellow = the move played", font=self.small, fill=DIM)
            y += 10 * s
        if value is not None:
            draw.text((6 * s, y), "progress to come (its value)", font=self.small, fill=DIM)
            y += 8 * s
            mid = 6 * s + (width - 12 * s) / 2
            half = (width - 12 * s) / 2
            draw.rectangle([6 * s, y, width - 6 * s, y + 5 * s], fill=EMPTY_CELL)
            end = mid + half * max(-1.0, min(1.0, value / VALUE_RANGE))
            draw.rectangle([min(mid, end), y, max(mid, end), y + 5 * s], fill=GOOD if value >= 0 else BAD)
            draw.line([(mid, y - s), (mid, y + 6 * s)], fill=DIM, width=max(1, s // 2))
            y += 7 * s
            draw.text((6 * s, y), f"{value:+.0f} px in the next ~7 s", font=self.font, fill=TEXT)
            y += 10 * s
        for i, line in enumerate(lines):
            draw.text((6 * s, height - (8 + 7 * (len(lines) - 1 - i)) * s), line, font=self.font, fill=TEXT)
        return image
