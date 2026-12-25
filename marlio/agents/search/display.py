"""Showing a search: the game, the search tree beside it, and how hard each move was.

A search doesn't find "a path in the level": it explores a *tree of
futures*. The root is the game now; each branch is one button combo held for
4 frames; each node is the game after that sequence of combos. Drawing that
tree, rather than where Mario goes, shows how the algorithm works and how
hard each move is:

* on open ground A* dives straight to the goal, so the tree is a single
  line with a few short side branches;
* in front of a tall pipe or an enemy the straight dive fails, and the tree
  fans out into hundreds or thousands of futures before one gets through.

A frame drawn by ``SearchDisplay`` has three parts:

* **left**, the game, enlarged, with the search's goal as a dashed line;
* **right**, the tree of the search that chose the current move. Left is
  now, right is later (one column per combo). Colours: blue explored
  (grown), grey-blue reused from the previous plan, green frontier (made,
  not grown yet), red Mario dies, yellow the plan picked;
* **bottom**, the difficulty strip: one bar per move, its height the
  number of futures tried (log scale), red when no future reached the goal.

``LevelMap`` builds the summary picture at the end of a level: the whole
level, with a heat map of where the search tried its futures and the same
difficulty bars underneath, placed where Mario was.

Nothing here is specific to A*: any search whose nodes have ``parent``,
``depth``, ``status`` and ``info`` (MCTS and Go-Explore later) can use it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from marlio.agents.search.game import SCREEN_CROP

BACKGROUND = (18, 18, 24)
TEXT = (235, 235, 235)
DIM = (150, 150, 165)
COLOURS = {
    "expanded": (90, 140, 255),
    "seed": (150, 150, 190),
    "open": (40, 210, 90),
    "goal": (255, 214, 0),
    "dead": (235, 55, 45),
}
PLAN = (255, 214, 0)
ROLLOUT, ROLLOUT_DIED = (95, 95, 112), (150, 70, 70)
COLOURS["rollout"] = ROLLOUT
GOAL_LINE = (255, 214, 0, 200)
EASY_BAR, HARD_BAR = (110, 160, 255), (235, 80, 60)

# A tree is drawn at least this many combos deep, so its scale doesn't jump
# between a short search and a long one.
MIN_DEPTH = 24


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
    reached_goal: bool = False

    def plan(self) -> list[int]:
        return []


def tree_layout(nodes: Sequence) -> dict[int, tuple[int, float]]:
    """(depth, row) for every node except duplicates, rows from 0 to leaves - 1.

    Leaves get one row each, in the order they appear depth-first, and every
    other node sits at the middle of its children, which is the classic way
    to draw a tree so branches never cross.
    """
    children: dict[int, list] = defaultdict(list)
    for node in nodes[1:]:
        if node.status != "duplicate":
            children[id(node.parent)].append(node)
    rows: dict[int, tuple[int, float]] = {}
    next_leaf = 0
    # Depth-first without recursion: (node, children visited yet?).
    stack = [(nodes[0], False)]
    while stack:
        node, done = stack.pop()
        kids = children.get(id(node), [])
        if not kids:
            rows[id(node)] = (node.depth, float(next_leaf))
            next_leaf += 1
        elif done:
            rows[id(node)] = (node.depth, sum(rows[id(kid)][1] for kid in kids) / len(kids))
        else:
            stack.append((node, True))
            stack.extend((kid, False) for kid in reversed(kids))
    return rows


class SearchDisplay:
    """Draws the game, the current search tree and the difficulty strip into one frame."""

    LEGEND = (("explored", "expanded"), ("reused", "seed"), ("frontier", "open"), ("dies", "dead"), ("plan", "plan"))

    def __init__(self, scale: int = 3, title: str = "A*", budget: int = 2000,
                 legend: Sequence[tuple[str, str]] | None = None, subtitle: str | None = None):
        self.scale = scale
        # (label, status) pairs under the tree; "plan" is the yellow path.
        self.legend = legend or self.LEGEND
        self.subtitle = subtitle or "left = now, right = later (4 frames per step)"
        self.title = title
        self.budget = budget
        self.game_size = (240 * scale, 224 * scale)
        self.panel_width = 180 * scale
        self.strip_height = 50 * scale
        self.size = (self.game_size[0] + self.panel_width, self.game_size[1] + self.strip_height)
        self.font = _font(6 * scale)
        self.small = _font(5 * scale)
        self.big = _font(8 * scale)
        self.history: list[tuple[int, bool]] = []  # (futures tried, reached the goal) per move
        self._last_tree = None
        self._panel_cache: tuple[tuple, Image.Image] | None = None

    # -- the whole frame ----------------------------------------------------
    def draw(self, screen: np.ndarray, screen_left: int, tree=None, lines: Sequence[str] = (),
             banner: str | None = None) -> np.ndarray:
        """One video frame. ``lines``: text under the tree; ``banner``: big text over the game."""
        if tree is not None and not isinstance(tree, PartialTree) and tree is not self._last_tree:
            self._last_tree = tree
            self.history.append((len(tree.nodes) - 1, bool(tree.reached_goal)))
        frame = Image.new("RGB", self.size, BACKGROUND)
        frame.paste(self._game(screen, screen_left, tree, banner), (0, 0))
        frame.paste(self._panel(tree, lines), (self.game_size[0], 0))
        frame.paste(self._strip(), (0, self.game_size[1]))
        return np.asarray(frame)

    def _game(self, screen: np.ndarray, screen_left: int, tree, banner: str | None) -> Image.Image:
        s = self.scale
        image = Image.fromarray(screen).resize(self.game_size, Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(image, "RGBA")
        if tree is not None and getattr(tree, "goal_x", None) is not None:
            x = (tree.goal_x - screen_left - SCREEN_CROP + 8) * s
            if 0 <= x < self.game_size[0]:
                for y in range(0, self.game_size[1], 6 * s):
                    draw.line([(x, y), (x, y + 3 * s)], fill=GOAL_LINE, width=s)
                draw.text((x - 4 * s, self.game_size[1] - 12 * s), "goal", font=self.small, fill=GOAL_LINE,
                          anchor="rs")
        if banner:
            width = draw.textlength(banner, font=self.big)
            box = [(self.game_size[0] - width) / 2 - 4 * s, 36 * s, (self.game_size[0] + width) / 2 + 4 * s, 50 * s]
            draw.rectangle(box, fill=(0, 0, 0, 190))
            draw.text((self.game_size[0] / 2, 43 * s), banner, font=self.big, fill=TEXT, anchor="mm")
        return image

    # -- the tree -----------------------------------------------------------
    def _panel(self, tree, lines: Sequence[str]) -> Image.Image:
        key = (id(tree), len(tree.nodes) if tree is not None else 0, tuple(lines))
        if self._panel_cache is not None and self._panel_cache[0] == key:
            return self._panel_cache[1]
        s = self.scale
        width, height = self.panel_width, self.game_size[1]
        image = Image.new("RGB", (width, height), BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((6 * s, 5 * s), f"{self.title} search tree for this move", font=self.font, fill=TEXT)
        draw.text((6 * s, 13 * s), self.subtitle, font=self.small, fill=DIM)
        area = (6 * s, 24 * s, width - 6 * s, height - (12 + 7 * max(len(lines), 1)) * s)
        if tree is not None and tree.nodes:
            self._draw_tree(draw, tree, area)
        # legend
        y = area[3] + 3 * s
        x = 6 * s
        for label, status in self.legend:
            colour = PLAN if status == "plan" else COLOURS[status]
            draw.rectangle([x, y + s, x + 4 * s, y + 4 * s], fill=colour)
            draw.text((x + 6 * s, y), label, font=self.small, fill=DIM)
            x += draw.textlength(label, font=self.small) + 12 * s
        for i, line in enumerate(lines):
            draw.text((6 * s, y + (8 + 7 * i) * s), line, font=self.font, fill=TEXT)
        self._panel_cache = (key, image)
        return image

    def _draw_tree(self, draw: ImageDraw.ImageDraw, tree, area) -> None:
        s = self.scale
        rows = tree_layout(tree.nodes)
        depth = max(MIN_DEPTH, max(d for d, _ in rows.values()))
        leaves = max(row for _, row in rows.values()) or 1
        x0, y0, x1, y1 = area

        def point(node):
            d, row = rows[id(node)]
            return x0 + d / depth * (x1 - x0), y0 + row / leaves * (y1 - y0) if leaves > 0 else (y0 + y1) / 2

        thin = max(1, s // 2)
        # MCTS nodes count their visits: draw much-visited branches thicker.
        root_visits = getattr(tree.nodes[0], "visits", 0)

        def width(node) -> int:
            if not root_visits:
                return thin
            return thin + round(2.5 * s * np.log1p(node.visits) / np.log1p(root_visits))

        # MCTS leaves: the random rollout played from them, a dotted line to
        # where it ended (dark red if Mario died in it).
        for node in tree.nodes:
            rollout = getattr(node, "rollout", None)
            if rollout is None or node.children or id(node) not in rows:
                continue
            (x, y), end = point(node), x0 + rollout[0] / depth * (x1 - x0)
            colour = ROLLOUT_DIED if rollout[1] else ROLLOUT
            for dot in np.arange(x + 2 * s, end, 3 * s):
                draw.line([(dot, y), (dot + s, y)], fill=colour, width=thin)
            if rollout[1]:
                draw.line([(end - s, y - s), (end + s, y + s)], fill=colour, width=thin)
                draw.line([(end - s, y + s), (end + s, y - s)], fill=colour, width=thin)
        for node in tree.nodes[1:]:
            if node.status == "duplicate" or id(node) not in rows:
                continue
            colour = COLOURS.get(node.status, COLOURS["expanded"])
            draw.line([point(node.parent), point(node)], fill=colour, width=width(node))
            if node.status == "dead":
                x, y = point(node)
                draw.line([(x - s, y - s), (x + s, y + s)], fill=colour, width=thin)
                draw.line([(x - s, y + s), (x + s, y - s)], fill=colour, width=thin)
        if tree.best is not None:
            plan = tree.best.path()
            if plan:
                draw.line([point(plan[0].parent)] + [point(node) for node in plan], fill=PLAN, width=s + 1)
        x, y = point(tree.nodes[0])
        draw.ellipse([x - 2 * s, y - 2 * s, x + 2 * s, y + 2 * s], fill=TEXT)

    # -- the difficulty strip -------------------------------------------------
    def _strip(self) -> Image.Image:
        s = self.scale
        width, height = self.size[0], self.strip_height
        image = Image.new("RGB", (width, height), BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((6 * s, 3 * s), "how hard each move was: futures tried (log scale), newest on the right",
                  font=self.small, fill=DIM)
        draw.text((width - 6 * s, 3 * s), "red = no way to the goal found", font=self.small, fill=HARD_BAR,
                  anchor="ra")
        top, bottom = 12 * s, height - 4 * s
        left, right = 26 * s, width - 6 * s
        top_value = np.log10(max(self.budget, 10))

        def y_of(count: int) -> float:
            return bottom - np.log10(max(count, 1)) / top_value * (bottom - top)

        for value in (10, 100, 1000):
            if value <= self.budget:
                y = y_of(value)
                draw.line([(left, y), (right, y)], fill=(45, 45, 55), width=1)
                draw.text((left - 2 * s, y), f"{value:,}", font=self.small, fill=DIM, anchor="rm")
        bar = max(2, s)
        visible = int((right - left) // bar)
        moves = self.history[-visible:]
        for i, (count, reached) in enumerate(moves):
            x = left + i * bar
            current = i == len(moves) - 1
            colour = PLAN if current else (EASY_BAR if reached else HARD_BAR)
            draw.rectangle([x, y_of(count), x + bar - 2, bottom], fill=colour)
        return image


class LevelMap:
    """The end-of-level summary: where on the level the search tried its futures.

    Feed it every frame played (``add_frame``) and every search
    (``add_search``); ``image()`` returns the whole level, darkened, with a
    heat map of the positions Mario was in across all the futures tried
    (brighter = more), and under it a bar per move at the x where Mario
    was, as tall as the number of futures that move needed.
    """

    CELL = 8

    def __init__(self, budget: int = 2000):
        self.budget = budget
        self.columns: dict[int, np.ndarray] = {}
        self.counts: dict[tuple[int, int], int] = defaultdict(int)
        self.moves: list[tuple[int, int, bool]] = []  # (x, futures tried, reached the goal)

    def add_frame(self, screen: np.ndarray, screen_left: int) -> None:
        # Column c of the (cropped) screen is level x = screen_left + c + crop.
        left = screen_left + SCREEN_CROP
        for c in range(screen.shape[1]):
            if left + c not in self.columns:
                self.columns[left + c] = screen[:, c].copy()

    def add_search(self, tree) -> None:
        self.moves.append((tree.root.info.x, len(tree.nodes) - 1, bool(tree.reached_goal)))
        for node in tree.nodes[1:]:
            if node.status != "duplicate" and node.info.y < 224:
                self.counts[(node.info.x // self.CELL, node.info.y // self.CELL)] += 1

    def image(self, title: str = "") -> Image.Image:
        from matplotlib import colormaps

        first, last = min(self.columns), max(self.columns)
        blank = np.zeros(3, np.uint8)
        level = np.stack([self.columns.get(x, np.tile(blank, (224, 1))) for x in range(first, last + 1)], 1)
        base = Image.fromarray((level * 0.45).astype(np.uint8)).convert("RGBA")
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        cmap = colormaps["inferno"]
        top = np.log10(max(self.counts.values(), default=1) + 1)
        for (cx, cy), count in self.counts.items():
            r, g, b, _ = cmap(0.3 + 0.7 * np.log10(count + 1) / top)
            # Mario's x, y is his sprite's top-left: shift to his middle, on the cropped screen.
            x = cx * self.CELL + 8 - first
            y = cy * self.CELL + 8 - SCREEN_CROP
            draw.rectangle([x, y, x + self.CELL - 1, y + self.CELL - 1],
                           fill=(int(r * 255), int(g * 255), int(b * 255), 215))
        level_image = Image.alpha_composite(base, layer).convert("RGB")
        scale = 2
        level_image = level_image.resize((level_image.width * scale, level_image.height * scale),
                                         Image.Resampling.NEAREST)
        chart = 140
        out = Image.new("RGB", (level_image.width, level_image.height + chart + 50), BACKGROUND)
        out.paste(level_image, (0, 50))
        draw = ImageDraw.Draw(out)
        font, small = _font(22), _font(16)
        draw.text((12, 12), title or "Where the search had to think (brighter = more futures tried there)",
                  font=font, fill=TEXT)
        bottom = out.height - 10
        top_value = np.log10(max(self.budget, 10))
        for x, count, reached in self.moves:
            px = (x + 8 - first) * scale
            h = np.log10(max(count, 1)) / top_value * (chart - 40)
            draw.line([(px, bottom), (px, bottom - h)], fill=EASY_BAR if reached else HARD_BAR, width=2)
        draw.text((12, level_image.height + 58), "futures tried per move, at the x where it was made (log); "
                  "red = no way to the goal found", font=small, fill=DIM)
        return out
