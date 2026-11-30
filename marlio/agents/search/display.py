"""Drawing a search tree over the game.

Every node of a search tree is a moment of the game that the search
*played* to find out what happens, so each one has a real trajectory: where
Mario went, frame by frame, from its parent to it. Drawing all of them over
the screen shows what the search considered before Mario moved:

* thin white lines: futures the search explored;
* red lines ending in an x: futures where Mario dies (pits, enemies);
* white dots: the frontier, futures waiting to be explored;
* the thick yellow line: the plan, the path the search picked; Mario plays
  its first steps, then searches again;
* the dashed line: the goal the search is trying to reach.

The tree is drawn in the level's coordinates and moved with the camera, so
it stays on the ground and pipes it was planned against while Mario plays.

The same picture works for any search that keeps trajectories in its
nodes (A* now; MCTS and Go-Explore later), so it lives here, not in astar/.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from marlio.agents.search.game import SCREEN_CROP

EXPLORED = (255, 255, 255, 150)
DEAD = (235, 50, 40, 200)
FRONTIER = (255, 255, 255, 220)
PLAN = (255, 214, 0, 255)
PLAN_OUTLINE = (0, 0, 0, 255)
GOAL = (255, 214, 0, 160)
PANEL = (0, 0, 0, 170)
TEXT = (255, 255, 255, 255)

# Mario's position in the RAM is the top-left of his sprite, in the NES's
# 256 x 240 picture; stable-retro's screen crops 8 px all round. Lines are
# drawn through the middle of a small Mario (16 x 16).
_OFFSET_X = 8 - SCREEN_CROP
_OFFSET_Y = 8 - SCREEN_CROP


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass
class PartialTree:
    """The first nodes of a search, to show the tree growing in the order it was searched."""

    nodes: list
    goal_x: int
    best: object = None


class SearchDisplay:
    """Draws a search tree and a few lines of text over the game screen."""

    def __init__(self, scale: int = 3):
        self.scale = scale
        self.font = _font(7 * scale)

    def _point(self, x: int, y: int, screen_left: int) -> tuple[float, float]:
        return ((x - screen_left + _OFFSET_X) * self.scale, (y + _OFFSET_Y) * self.scale)

    def _line(self, node, screen_left: int) -> list[tuple[float, float]]:
        start = node.parent.trail[-1] if node.parent is not None and node.parent.trail else node.trail[0]
        return [self._point(x, y, screen_left) for x, y in (start, *node.trail)]

    def draw(self, screen: np.ndarray, screen_left: int, tree=None, text: Sequence[str] = ()) -> np.ndarray:
        """The screen, enlarged ``scale`` times, with ``tree`` and ``text`` on top.

        ``tree``: a search result with ``nodes`` (each with ``parent``,
        ``trail`` and ``status``), ``best`` (whose ``path()`` is the plan)
        and ``goal_x``; or None to draw the game only.
        """
        height, width = screen.shape[:2]
        s = self.scale
        image = Image.fromarray(screen).resize((width * s, height * s), Image.Resampling.NEAREST).convert("RGBA")
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        if tree is not None:
            self._draw_tree(draw, tree, screen_left, image.size)
        if text:
            self._draw_text(draw, text)
        return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))

    def _draw_tree(self, draw: ImageDraw.ImageDraw, tree, screen_left: int, size) -> None:
        s = self.scale
        goal_x = (tree.goal_x - screen_left + _OFFSET_X) * s
        if 0 <= goal_x < size[0]:
            for y in range(0, size[1], 6 * s):
                draw.line([(goal_x, y), (goal_x, y + 3 * s)], fill=GOAL, width=max(1, s // 2 + 1))
        for node in tree.nodes:
            if node.parent is None or node.status == "duplicate":
                continue
            line = self._line(node, screen_left)
            if node.status == "dead":
                draw.line(line, fill=DEAD, width=max(1, s // 2 + 1))
                x, y = line[-1]
                r = 2 * s
                draw.line([(x - r, y - r), (x + r, y + r)], fill=DEAD, width=s)
                draw.line([(x - r, y + r), (x + r, y - r)], fill=DEAD, width=s)
            else:
                draw.line(line, fill=EXPLORED, width=max(1, s // 2 + 1))
                if node.status == "open":
                    x, y = line[-1]
                    r = s * 0.8
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=FRONTIER)
        plan = tree.best.path() if tree.best is not None else []
        if plan:
            points = [self._point(*plan[0].parent.trail[-1], screen_left)]
            for node in plan:
                points += [self._point(x, y, screen_left) for x, y in node.trail]
            draw.line(points, fill=PLAN_OUTLINE, width=3 * s, joint="curve")
            draw.line(points, fill=PLAN, width=s + 1, joint="curve")

    def _draw_text(self, draw: ImageDraw.ImageDraw, text: Sequence[str]) -> None:
        s = self.scale
        pad = 3 * s
        line_height = 9 * s
        widths = [draw.textlength(line, font=self.font) for line in text]
        top = 30 * s  # below the game's own score line
        box = [pad, top, pad * 3 + max(widths), top + pad * 2 + line_height * len(text)]
        draw.rectangle(box, fill=PANEL)
        for i, line in enumerate(text):
            draw.text((pad * 2, top + pad + i * line_height), line, font=self.font, fill=TEXT)
