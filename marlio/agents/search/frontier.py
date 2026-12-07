"""Animating A* one expansion at a time: the frontier, the queue, the 6 children.

``compare.py`` shows *how much* each search grows; this shows *how* A*
grows, slowly enough to follow every decision. Every step of A* is:

1. **pop**: take the node with the smallest ``f`` out of the priority queue
   (the frontier) and load its savestate;
2. **expand**: play each of the 6 button combos for 4 frames from it. Each
   child is either *pruned* (Mario dies), a *duplicate* (same spot and
   speed as a node we already have, at no lower cost: dropped), the *goal*
   (past the goal line and still alive: stop), or *queued*;
3. **push**: the queued children join the queue, which stays sorted by ``f``.

Everything is shown in **pixels**, the way the numbers are easiest to feel:

* ``g`` = frames used x 3 (Mario's top speed, 3 px per frame), + 360 if hurt;
* ``h`` = ``goal_x - x``, the pixels still to go;
* ``f = g + w * h`` (``w = 2`` for the weighted A* we play with).

That is the planner's own ``f`` (in frames) times 3, so the order is
exactly the one ``AStarPlanner`` used. Nothing is re-searched here: the
animation replays a finished ``SearchResult`` (``expansions`` rebuilds the
queue before and after each step from the nodes' ``expanded_at``).

A frame has the game (with every future tried drawn as Mario's real path),
the search tree under it, and on the right the node being expanded with
its 6 children, and the queue.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from marlio.agents.search.actions import ACTIONS
from marlio.agents.search.astar.planner import MAX_SPEED, Node, SearchResult
from marlio.agents.search.compare import ACTION_COLOURS, DEAD, _faded
from marlio.agents.search.display import BACKGROUND, DIM, TEXT, _font, tree_layout
from marlio.agents.search.game import SCREEN_CROP

PX = MAX_SPEED              # pixels per frame: turns frames into pixels
GOAL = (255, 214, 0)
QUEUED = (60, 220, 110)
DUPLICATE = (150, 150, 165)
HIGHLIGHT = (255, 255, 255)
PANEL = (28, 28, 38)
_BUTTONS = (("<", 0x40), (">", 0x80), ("B", 0x02), ("A", 0x01))
_NAMES = dict((byte, name) for name, byte in ACTIONS)


@dataclass
class Expansion:
    """One step of A*: the node popped, its children, the queue before and after."""

    index: int
    node: Node
    children: list[Node]
    before: list[Node]          # the queue sorted by f, ``node`` first
    after: list[Node]           # the queue once the children are in


def expansions(result: SearchResult) -> list[Expansion]:
    """Rebuild every step of a finished (A*-mode, unseeded) search, in order."""
    nodes = result.nodes
    order = {id(node): i for i, node in enumerate(nodes)}
    children: dict[int, list[Node]] = defaultdict(list)
    for node in nodes[1:]:
        children[node.parent.expanded_at].append(node)
    grown = sorted((node for node in nodes if node.expanded_at >= 0), key=lambda node: node.expanded_at)

    def priority(node):          # the planner's: smallest f, ties to the newest
        return node.f, -order[id(node)]

    frontier = [nodes[0]]
    steps = []
    for k, node in enumerate(grown):
        before = sorted(frontier, key=priority)
        if before[0] is not node:
            raise ValueError(f"step {k}: the queue doesn't match the search (was it seeded or not A*?)")
        frontier.remove(node)
        kids = children.get(k, [])
        frontier.extend(kid for kid in kids if kid.status in ("open", "expanded"))
        steps.append(Expansion(k, node, kids, before, sorted(frontier, key=priority)))
    return steps


class FrontierAnimation:
    """Draws the frames of an A* search being replayed step by step."""

    def __init__(self, result: SearchResult, screen: np.ndarray, screen_left: int, weight: float, title: str,
                 size: tuple[int, int] = (1920, 1080)):
        self.result = result
        self.steps = expansions(result)
        self.weight = weight
        self.title = title
        self.size = size
        self.screen_left = screen_left
        self.goal_x = result.goal_x
        self.number = {id(node): i for i, node in enumerate(result.nodes)}
        s = self.s = size[0] / 1920
        self.header = int(58 * s)
        self.narration_h = int(64 * s)
        top = self.header + self.narration_h
        self.left_w = int(800 * s)
        self.zoom = (self.left_w - 32 * s) / 240
        self.game_box = (int(16 * s), top)
        self.game_size = (round(240 * self.zoom), round(224 * self.zoom))
        self.tree_box = (int(16 * s), top + self.game_size[1] + int(10 * s), self.left_w - int(16 * s),
                         size[1] - int(46 * s))
        self.right_x = self.left_w + int(10 * s)
        self.card_box = (self.right_x, top, size[0] - int(16 * s), top + int(400 * s))
        self.queue_box = (self.right_x, self.card_box[3] + int(14 * s), size[0] - int(16 * s),
                          size[1] - int(46 * s))
        self.big, self.font, self.small = _font(int(26 * s)), _font(int(19 * s)), _font(int(16 * s))
        # The game, with the goal line, and a layer of every future tried so far.
        self.game = Image.fromarray(screen).resize(self.game_size, Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(self.game)
        gx = self._sx(self.goal_x)
        for y in range(0, self.game_size[1], round(6 * self.zoom)):
            draw.line([(gx, y), (gx, y + 3 * self.zoom)], fill=GOAL, width=max(1, round(self.zoom / 2)))
        label = f"goal x {self.goal_x}"
        box = draw.textbbox((gx - 6 * s, 8 * s), label, font=self.small, anchor="ra")
        draw.rectangle([box[0] - 4 * s, box[1] - 3 * s, box[2] + 4 * s, box[3] + 3 * s], fill=(0, 0, 0))
        draw.text((gx - 6 * s, 8 * s), label, font=self.small, fill=GOAL, anchor="ra")
        self.trails = self.game.copy()
        # The tree, laid out once from the whole search so nothing moves.
        self.tree_rows = tree_layout(result.nodes)
        x0, y0, x1, y1 = self.tree_box
        self.tree_area = (x0 + 10 * s, y0 + 34 * s, x1 - 10 * s, y1 - 8 * s)
        depth = max(d for d, _ in self.tree_rows.values()) or 1
        leaves = max(row for _, row in self.tree_rows.values()) or 1
        ax0, ay0, ax1, ay1 = self.tree_area
        self.tree_points = {key: (ax0 + d / depth * (ax1 - ax0), ay0 + row / leaves * (ay1 - ay0))
                            for key, (d, row) in self.tree_rows.items()}
        self.tree = Image.new("RGB", (int(x1 - x0), int(y1 - y0)), PANEL)
        tdraw = ImageDraw.Draw(self.tree)
        tdraw.text((10 * s, 6 * s), "search tree: left = now, right = later (one column per move)",
                   font=self.small, fill=DIM)
        self._committed = 0

    # -- coordinates -----------------------------------------------------------
    def _sx(self, x: float) -> float:
        """Game x (Mario's left edge, in the level) to a pixel of the enlarged picture (his middle)."""
        return (x - self.screen_left - SCREEN_CROP + 8) * self.zoom

    def _sy(self, y: float, power: int) -> float:
        # y is the top of big Mario's sprite; small Mario is the lower half.
        return (y - SCREEN_CROP + (8 if power else 16)) * self.zoom

    def _trail(self, node: Node) -> list[tuple[float, float]]:
        start = node.parent.trail[-1] if node.parent is not None else node.trail[0]
        return [(self._sx(x), self._sy(y, node.info.power)) for x, y in [start, *node.trail]]

    def _tp(self, node: Node) -> tuple[float, float]:
        x, y = self.tree_points[id(node)]
        return x - self.tree_box[0], y - self.tree_box[1]

    # -- numbers in pixels -------------------------------------------------------
    def g(self, node: Node) -> int:
        return round(node.g * PX)

    def h(self, node: Node) -> int:
        return 0 if node.info.cleared else max(0, self.goal_x - node.info.x)

    def f(self, node: Node) -> int:
        return round(self.g(node) + self.weight * self.h(node))

    def w(self) -> str:
        return f"{self.weight:g}"

    def name(self, node: Node) -> str:
        return f"#{self.number[id(node)]}"

    # -- the layers that only grow ---------------------------------------------------
    def commit(self, upto: int) -> None:
        """Draw the children of steps before ``upto`` into the lasting layers."""
        draw = ImageDraw.Draw(self.trails)
        tdraw = ImageDraw.Draw(self.tree)
        width = max(1, round(self.zoom / 2))
        while self._committed < min(upto, len(self.steps)):
            step = self.steps[self._committed]
            self._committed += 1
            if step.node.parent is not None and id(step.node) in self.tree_points:
                tdraw.line([self._tp(step.node.parent), self._tp(step.node)],
                           fill=ACTION_COLOURS[step.node.action], width=max(2, round(2 * self.s)))
            for kid in step.children:
                if kid.status == "duplicate":
                    continue
                colour = DEAD if kid.status == "dead" else ACTION_COLOURS[kid.action]
                draw.line(self._trail(kid), fill=_faded(colour, 0.55), width=width)
                if id(kid) in self.tree_points:
                    tdraw.line([self._tp(kid.parent), self._tp(kid)], fill=_faded(colour, 0.45), width=1)

    # -- a frame -------------------------------------------------------------------
    def frame(self, k: int | None, phase: str = "push", shown: int = 6, narration: str = "",
              live: np.ndarray | None = None, plan: bool = False, counters: bool = True) -> np.ndarray:
        """Step ``k`` in ``phase`` "pop" (choosing), "child" (``shown`` children made) or "push".

        ``k`` None: before the first step. ``live``: a game picture to show
        instead of the search's moment. ``plan``: draw the path found.
        """
        s = self.s
        step = self.steps[k] if k is not None else None
        self.commit(k if k is not None else 0)
        image = Image.new("RGB", self.size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((20 * s, 14 * s), self.title, font=self.big, fill=TEXT)
        if counters:
            grown = 0 if k is None else k + (phase != "pop")
            made = sum(len(st.children) for st in self.steps[:k]) if k is not None else 0
            if step is not None and phase != "pop":
                made += min(shown, len(step.children))
            queue = len(step.before) if step is not None and phase == "pop" else (
                len(step.after) if step is not None and phase == "push" else
                (len(step.before) - 1 + sum(1 for c in step.children[:shown] if c.status in ("open", "expanded"))
                 if step is not None else 1))
            draw.text((self.size[0] - 20 * s, 20 * s), f"grown {grown:,}    made {made:,}    in the queue {queue:,}",
                      font=self.font, fill=TEXT, anchor="ra")
        # narration
        ny = self.header
        draw.rectangle([16 * s, ny, self.size[0] - 16 * s, ny + self.narration_h - 10 * s], fill=PANEL)
        draw.text((30 * s, ny + (self.narration_h - 10 * s) / 2), narration, font=self.font, fill=TEXT, anchor="lm")
        image.paste(self._game_image(step, phase, shown, live, plan), self.game_box)
        image.paste(self._tree_image(step, phase, shown, plan), self.tree_box[:2])
        self._card(draw, step, phase, shown)
        self._queue(draw, step, phase, shown)
        self._legend(draw)
        return np.asarray(image)

    def _game_image(self, step, phase, shown, live, plan) -> Image.Image:
        if live is not None:
            return Image.fromarray(live).resize(self.game_size, Image.Resampling.NEAREST)
        image = self.trails.copy()
        draw = ImageDraw.Draw(image)
        z = self.zoom
        if plan:
            path = self.result.best.path()
            points = [p for node in path for p in self._trail(node)]
            draw.line(points, fill=(0, 0, 0), width=round(z * 2))
            draw.line(points, fill=HIGHLIGHT, width=round(z))
        if step is not None:
            node = step.node
            path = node.path()
            if path:
                points = [p for n in path for p in self._trail(n)]
                draw.line(points, fill=HIGHLIGHT, width=max(2, round(z * 0.7)))
            x, y = self._trail(node)[-1]
            r = 5 * z
            kids = [] if phase == "pop" else step.children[:shown if phase == "child" else len(step.children)]
            if kids:
                for kid in kids:
                    trail = self._trail(kid)
                    if kid.status == "duplicate":
                        ex, ey = trail[-1]
                        draw.ellipse([ex - 2.5 * z, ey - 2.5 * z, ex + 2.5 * z, ey + 2.5 * z], outline=DUPLICATE,
                                     width=max(1, round(z / 2)))
                        continue
                    colour = {"dead": DEAD, "goal": GOAL}.get(kid.status, ACTION_COLOURS[kid.action])
                    draw.line(trail, fill=(0, 0, 0), width=round(z * 1.6))
                    draw.line(trail, fill=colour, width=max(2, round(z * 0.9)))
                    ex, ey = trail[-1]
                    if kid.status == "dead":
                        draw.line([(ex - 3 * z, ey - 3 * z), (ex + 3 * z, ey + 3 * z)], fill=DEAD, width=round(z))
                        draw.line([(ex - 3 * z, ey + 3 * z), (ex + 3 * z, ey - 3 * z)], fill=DEAD, width=round(z))
                    else:
                        draw.ellipse([ex - 1.6 * z, ey - 1.6 * z, ex + 1.6 * z, ey + 1.6 * z], fill=colour,
                                     outline=(0, 0, 0))
            draw.ellipse([x - r, y - r, x + r, y + r], outline=HIGHLIGHT, width=max(2, round(z * 0.8)))
        return image

    def _tree_image(self, step, phase, shown, plan) -> Image.Image:
        image = self.tree.copy()
        draw = ImageDraw.Draw(image)
        s = self.s
        if plan:
            path = self.result.best.path()
            pts = [self._tp(self.result.root)] + [self._tp(n) for n in path if id(n) in self.tree_points]
            draw.line(pts, fill=HIGHLIGHT, width=max(3, round(3 * s)))
        if step is not None:
            if phase != "pop":
                for kid in step.children[:shown if phase == "child" else len(step.children)]:
                    if id(kid) not in self.tree_points:
                        continue
                    colour = {"dead": DEAD, "goal": GOAL}.get(kid.status, ACTION_COLOURS[kid.action])
                    draw.line([self._tp(kid.parent), self._tp(kid)], fill=colour, width=max(2, round(2 * s)))
            x, y = self._tp(step.node)
            draw.ellipse([x - 6 * s, y - 6 * s, x + 6 * s, y + 6 * s], outline=HIGHLIGHT, width=max(2, round(2 * s)))
        x, y = self._tp(self.result.root)
        draw.ellipse([x - 4 * s, y - 4 * s, x + 4 * s, y + 4 * s], fill=TEXT)
        return image

    def _buttons(self, draw, x, y, byte) -> float:
        s = self.s
        for label, bit in _BUTTONS:
            on = bool(byte & bit)
            box = [x, y, x + 22 * s, y + 22 * s]
            draw.rounded_rectangle(box, radius=4 * s, fill=(235, 235, 235) if on else (45, 45, 58))
            draw.text((x + 11 * s, y + 11 * s), label, font=self.small, fill=(20, 20, 26) if on else (90, 90, 105),
                      anchor="mm")
            x += 26 * s
        return x

    def _card(self, draw, step, phase, shown) -> None:
        s = self.s
        x0, y0, x1, y1 = self.card_box
        draw.rectangle(self.card_box, fill=PANEL)
        if step is None:
            lines = ["Each step of A*:",
                     "1. pop: take the node with the smallest f out of the queue",
                     "2. expand: try all 6 button combos from it, 4 frames each",
                     "3. push: put the children that survive into the queue",
                     "",
                     "in pixels:  g = frames used x 3 (+360 if hurt)",
                     "            h = goal x - Mario's x",
                     f"            f = g + {self.w()} h"]
            for i, line in enumerate(lines):
                draw.text((x0 + 20 * s, y0 + (18 + 40 * i) * s), line, font=self.font, fill=TEXT if line else DIM)
            return
        node = step.node
        moves = len(node.path())
        draw.text((x0 + 20 * s, y0 + 14 * s), f"Expanding {self.name(node)}", font=self.big, fill=HIGHLIGHT)
        draw.text((x0 + 300 * s, y0 + 20 * s),
                  f"{moves} move{'s' if moves != 1 else ''} from now   x {node.info.x}   "
                  f"f = {self.g(node)} + {self.w()}·{self.h(node)} = {self.f(node)}", font=self.font, fill=TEXT)
        cols = [20, 60, 300, 420, 560, 640, 730, 830]
        hy = y0 + 66 * s
        for cx, label in zip(cols, ["", "combo (4 frames)", "buttons", "Mario's x", "g", "h", "f", "result"]):
            draw.text((x0 + cx * s, hy), label, font=self.small, fill=DIM)
        made = {kid.action: kid for kid in step.children}
        visible = shown if phase == "child" else (0 if phase == "pop" else len(step.children))
        shown_kids = {id(kid) for kid in step.children[:visible]}
        for i, (combo, byte) in enumerate(ACTIONS):
            y = hy + (32 + 47 * i) * s
            kid = made.get(byte)
            is_current = phase == "child" and kid is not None and step.children.index(kid) == visible - 1
            if is_current:
                draw.rectangle([x0 + 8 * s, y - 8 * s, x1 - 8 * s, y + 32 * s], fill=(50, 50, 66))
            draw.rectangle([x0 + cols[0] * s, y + 2 * s, x0 + (cols[0] + 22) * s, y + 22 * s],
                           fill=ACTION_COLOURS[byte])
            draw.text((x0 + cols[1] * s, y + 12 * s), combo, font=self.font, fill=TEXT, anchor="lm")
            self._buttons(draw, x0 + cols[2] * s, y + 1 * s, byte)
            if kid is None or id(kid) not in shown_kids:
                if kid is None and visible >= len(step.children) and phase != "pop":
                    draw.text((x0 + cols[3] * s, y + 12 * s), "not tried: goal already found", font=self.small,
                              fill=DIM, anchor="lm")
                continue
            dx = kid.info.x - node.info.x
            draw.text((x0 + cols[3] * s, y + 12 * s), f"{kid.info.x} ({dx:+d})", font=self.font, fill=TEXT,
                      anchor="lm")
            draw.text((x0 + cols[4] * s, y + 12 * s), f"{self.g(kid)}", font=self.font, fill=TEXT, anchor="lm")
            draw.text((x0 + cols[5] * s, y + 12 * s), f"{self.h(kid)}", font=self.font, fill=TEXT, anchor="lm")
            if kid.status in ("open", "expanded", "goal"):
                draw.text((x0 + cols[6] * s, y + 12 * s), f"{self.f(kid)}", font=self.font, fill=TEXT, anchor="lm")
            result, colour = {
                "dead": ("dies: pruned", DEAD),
                "duplicate": ("duplicate: dropped", DUPLICATE),
                "goal": ("GOAL! stop", GOAL),
            }.get(kid.status, (f"{self.name(kid)} -> queue", QUEUED))
            draw.text((x0 + cols[7] * s, y + 12 * s), result, font=self.font, fill=colour, anchor="lm")

    def _queue(self, draw, step, phase, shown) -> None:
        s = self.s
        x0, y0, x1, y1 = self.queue_box
        draw.rectangle(self.queue_box, fill=PANEL)
        if step is None:
            queue, new, popped = [self.result.root], set(), None
        elif phase == "pop":
            queue, new, popped = step.before, set(), step.node
        elif phase == "child":
            kids = [kid for kid in step.children[:shown] if kid.status in ("open", "expanded")]
            ids = {id(kid) for kid in kids}
            queue = [node for node in step.after if id(node) not in {id(c) for c in step.children} or id(node) in ids]
            new, popped = ids, None
        else:
            queue, new, popped = step.after, {id(kid) for kid in step.children}, None
        draw.text((x0 + 20 * s, y0 + 12 * s), "The queue (frontier): a min-heap, the smallest f comes out next",
                  font=self.font, fill=TEXT)
        cols = [20, 90, 170, 470, 560, 650, 740, 830]
        hy = y0 + 50 * s
        for cx, label in zip(cols, ["rank", "node", "last combo", "moves", "x", "g", "h", "f"]):
            draw.text((x0 + cx * s, hy), label, font=self.small, fill=DIM)
        row_h = 33 * s
        rows = int((y1 - hy - 40 * s) // row_h)
        for i, node in enumerate(queue[:rows]):
            y = hy + 26 * s + i * row_h
            if node is popped:
                draw.rectangle([x0 + 8 * s, y - 4 * s, x1 - 8 * s, y + row_h - 6 * s], fill=(70, 70, 90))
            elif id(node) in new:
                draw.rectangle([x0 + 8 * s, y - 4 * s, x1 - 8 * s, y + row_h - 6 * s], fill=(28, 62, 40))
            colour = HIGHLIGHT if node is popped else TEXT
            mid = y + row_h / 2 - 5 * s
            draw.text((x0 + cols[0] * s, mid), f"{i + 1}", font=self.font, fill=DIM, anchor="lm")
            draw.text((x0 + cols[1] * s, mid), self.name(node), font=self.font, fill=colour, anchor="lm")
            if node.parent is not None:
                draw.rectangle([x0 + cols[2] * s, mid - 9 * s, x0 + (cols[2] + 18) * s, mid + 9 * s],
                               fill=ACTION_COLOURS[node.action])
                draw.text((x0 + (cols[2] + 28) * s, mid), _NAMES[node.action], font=self.font, fill=colour,
                          anchor="lm")
            else:
                draw.text((x0 + cols[2] * s, mid), "(start: the game now)", font=self.font, fill=colour, anchor="lm")
            for cx, value in zip(cols[3:], [len(node.path()), node.info.x, self.g(node), self.h(node), self.f(node)]):
                draw.text((x0 + cx * s, mid), f"{value}", font=self.font, fill=colour, anchor="lm")
            if node is popped:
                draw.text((x1 - 20 * s, mid), "<- next out", font=self.font, fill=HIGHLIGHT, anchor="rm")
            elif id(node) in new:
                draw.text((x1 - 20 * s, mid), "new", font=self.font, fill=QUEUED, anchor="rm")
        more = len(queue) - rows
        hidden_new = sum(1 for node in queue[rows:] if id(node) in new)
        if more > 0:
            text = f"... and {more:,} more further down"
            if hidden_new:
                text += f" ({hidden_new} of them new)"
            draw.text((x0 + 20 * s, y1 - 22 * s), text, font=self.small, fill=DIM, anchor="lm")

    def _legend(self, draw) -> None:
        s = self.s
        y = self.size[1] - 34 * s
        x = 20 * s
        items = [(name, ACTION_COLOURS[byte]) for name, byte in ACTIONS] + [("dies", DEAD), ("goal", GOAL)]
        for name, colour in items:
            draw.rectangle([x, y + 3 * s, x + 16 * s, y + 19 * s], fill=colour)
            draw.text((x + 22 * s, y), name, font=self.small, fill=TEXT)
            x += draw.textlength(name, font=self.small) + 46 * s
        draw.text((self.size[0] - 20 * s, y), "white = the node being expanded   grey ring = duplicate",
                  font=self.small, fill=DIM, anchor="ra")

