"""A* for everyone: Mario imagines futures, scores them with f = g + h, explores the best.

This is the explainer for a general audience (``scripts/explain_futures.py``).
Where ``frontier.py`` shows every number of every step, this shows the one
idea, with pictures:

* every child of a node is **another future**: a real game state, made by
  playing one button combo from the parent's savestate. It is drawn twice:
  as a *ghost* Mario on the game (with a numbered arrow from Mario now) and as a card
  with a picture of that state;
* every future gets a score **f = g + h**, drawn as a two-colour bar:
  ``g`` (orange) the time already spent getting there, ``h`` (blue) the
  best-case time still needed (the distance to the goal at top speed). The
  shortest bar is the most promising future;
* A* always explores the future with the smallest f next, even when that
  means going back to one it set aside earlier.

Steps here are longer than in the real planner (half a second instead of
4 frames) so the six futures really look different. Everything else is
the real ``AStarPlanner``: same loop, same g and h (here in seconds: frames
/ 60), real deaths and real duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from marlio.agents.search.actions import ACTIONS
from marlio.agents.search.astar.planner import MAX_SPEED, Node, SearchResult
from marlio.agents.search.compare import ACTION_COLOURS, DEAD
from marlio.agents.search.display import BACKGROUND, DIM, TEXT, _font, tree_layout
from marlio.agents.search.frontier import expansions
from marlio.agents.search.game import SCREEN_CROP, Game

FPS = 60
G_COLOUR = (255, 159, 28)        # time spent
H_COLOUR = (76, 154, 255)        # time still needed, at best
BEST = (255, 214, 0)
MERGED = (150, 150, 165)
PANEL = (28, 28, 38)
# The three colours small Mario is drawn with, to cut him out of a screen.
MARIO_COLOURS = np.array([(216, 40, 0), (136, 112, 0), (248, 152, 56)])
# Plain names for the button combos.
PLAIN = {
    0x82: "run", 0x83: "run + jump", 0x01: "jump", 0x00: "wait", 0x42: "back", 0x43: "back + jump",
}
_BUTTONS = (("<", 0x40), (">", 0x80), ("B", 0x02), ("A", 0x01))


def screens(game: Game, result: SearchResult, root_screen: np.ndarray, frames: int) -> dict[int, np.ndarray]:
    """The picture of every future (node), by replaying its combo from its parent."""
    out = {id(result.root): root_screen}
    for node in result.nodes[1:]:
        if not node.parent.state:
            continue
        game.load(node.parent.state)
        for _ in range(frames):
            game.frame(node.action)
            info = game.info()
            if info.dead or info.cleared:
                break
        out[id(node)] = game.screen()
    return out


def mario_sprite(screen: np.ndarray, x: int, y: int, screen_left: int) -> Image.Image:
    """Mario cut out of ``screen`` (transparent around him), 20 x 34 px, from (x - 10, y - 8)."""
    sx, sy = x - screen_left - SCREEN_CROP - 2, y - SCREEN_CROP
    box = np.zeros((34, 20, 4), np.uint8)
    h, w = screen.shape[:2]
    x0, y0, x1, y1 = max(sx, 0), max(sy, 0), min(sx + 20, w), min(sy + 34, h)
    if x1 <= x0 or y1 <= y0:
        return Image.fromarray(box, "RGBA")
    crop = screen[y0:y1, x0:x1].astype(int)
    mask = (np.abs(crop[:, :, None, :] - MARIO_COLOURS[None, None]).sum(-1) < 30).any(-1)
    box[y0 - sy:y1 - sy, x0 - sx:x1 - sx, :3] = crop
    box[y0 - sy:y1 - sy, x0 - sx:x1 - sx, 3] = mask * 255
    return Image.fromarray(box, "RGBA")


def seconds(frames: float) -> float:
    return frames / FPS


@dataclass
class Score:
    g: float     # seconds spent
    h: float     # seconds still needed, at best

    @property
    def f(self) -> float:
        return self.g + self.h


class FuturesExplainer:
    """Draws frames: the game with ghost futures, the fan of 6 future cards, the tree."""

    def __init__(self, game: Game, result: SearchResult, root_screen: np.ndarray, frames: int, title: str,
                 size: tuple[int, int] = (1920, 1080)):
        self.result = result
        self.steps = expansions(result)
        self.frames = frames
        self.title = title
        self.size = size
        self.goal_x = result.goal_x
        self.screens = screens(game, result, root_screen, frames)
        s = self.s = size[0] / 1920
        self.caption_font, self.big, self.font, self.small = (_font(int(40 * s)), _font(int(28 * s)),
                                                              _font(int(22 * s)), _font(int(17 * s)))
        self.zoom = 3 * s
        self.game_pos = (int(20 * s), int(96 * s))
        self.game_size = (round(240 * self.zoom), round(224 * self.zoom))
        self.fan = (int(760 * s), int(96 * s), int(1900 * s), int(96 * s) + self.game_size[1])
        self.tree_box = (int(20 * s), self.fan[3] + int(14 * s), int(1900 * s), size[1] - int(16 * s))
        fmax = max(self.score(node).f for node in result.nodes)
        self.bar_scale = 300 * s / max(fmax, 0.1)
        # The tree overview, laid out once.
        self.rows = tree_layout(result.nodes)
        depth = max(d for d, _ in self.rows.values()) or 1
        leaves = max(r for _, r in self.rows.values()) or 1
        x0, y0, x1, y1 = self.tree_box
        ax0, ay0, ax1, ay1 = x0 + 260 * s, y0 + 20 * s, x1 - 30 * s, y1 - 20 * s
        self.points = {key: (ax0 + d / max(depth, 4) * (ax1 - ax0), ay0 + r / leaves * (ay1 - ay0))
                       for key, (d, r) in self.rows.items()}

    # -- numbers -------------------------------------------------------------------
    def score(self, node: Node) -> Score:
        h = 0.0 if node.info.cleared else max(0, self.goal_x - node.info.x) / MAX_SPEED
        return Score(seconds(node.g), seconds(h))

    # -- pieces ------------------------------------------------------------------------
    def _thumb(self, node: Node, size: int) -> Image.Image:
        """A picture of the future: the game around Mario in that state."""
        screen = self.screens.get(id(node))
        if screen is None:
            return Image.new("RGB", (size, size), (40, 40, 50))
        info = node.info
        cx = info.x - info.screen_left - SCREEN_CROP + 8
        cy = min(max(info.y - SCREEN_CROP + 16, 0), 223)
        half = 28
        x0 = min(max(cx - half, 0), 240 - 2 * half)
        y0 = min(max(cy - half - 8, 0), 224 - 2 * half)
        crop = Image.fromarray(screen).crop((x0, y0, x0 + 2 * half, y0 + 2 * half))
        return crop.resize((size, size), Image.Resampling.NEAREST)

    def _game(self, parent: Node, kids: list[Node], best: Node | None, live: np.ndarray | None) -> Image.Image:
        z = self.zoom
        if live is not None:
            return Image.fromarray(live).resize(self.game_size, Image.Resampling.NEAREST)
        image = Image.fromarray(self.screens[id(parent)]).resize(self.game_size, Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(image, "RGBA")
        left = parent.info.screen_left
        gx = (self.goal_x - left - SCREEN_CROP + 8) * z
        if gx < self.game_size[0]:
            for y in range(0, self.game_size[1], round(8 * z)):
                draw.line([(gx, y), (gx, y + 4 * z)], fill=(255, 214, 0, 230), width=max(2, round(z)))
            box = draw.textbbox((gx - 6 * z, 40 * z), "goal", font=self.font, anchor="ra")
            draw.rectangle([box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4], fill=(0, 0, 0, 200))
            draw.text((gx - 6 * z, 40 * z), "goal", font=self.font, fill=(255, 214, 0), anchor="ra")
        arrows = []
        for kid in kids:
            screen = self.screens.get(id(kid))
            if screen is None:
                continue
            sprite = mario_sprite(screen, kid.info.x, kid.info.y, kid.info.screen_left)
            arr = np.asarray(sprite).copy()
            tint = np.array(DEAD if kid.status == "dead" else ACTION_COLOURS[kid.action])
            arr[:, :, :3] = (arr[:, :, :3] * 0.55 + tint * 0.45).astype(np.uint8)
            arr[:, :, 3] = (arr[:, :, 3] * (0.95 if kid is best else 0.7)).astype(np.uint8)
            ghost = Image.fromarray(arr, "RGBA").resize((round(20 * z), round(34 * z)), Image.Resampling.NEAREST)
            px = (kid.info.x - left - SCREEN_CROP - 2) * z
            py = (kid.info.y - SCREEN_CROP) * z
            image.paste(ghost, (round(px), round(py)), ghost)
            if kid.status == "dead":
                cx, cy = px + 10 * z, py + 24 * z
                for a, b in (((-6, -6), (6, 6)), ((-6, 6), (6, -6))):
                    draw.line([(cx + a[0] * z, cy + a[1] * z), (cx + b[0] * z, cy + b[1] * z)], fill=DEAD,
                              width=round(2 * z))
            if kid is best:
                cx, cy = px + 10 * z, py + 24 * z
                draw.ellipse([cx - 13 * z, cy - 13 * z, cx + 13 * z, cy + 13 * z], outline=BEST, width=round(z))
            arrows.append(kid)
        self._arrows(draw, parent, arrows)
        return image

    def _centre(self, node: Node, left: int) -> tuple[float, float]:
        """Mario's middle in a node's state, on the enlarged picture of a screen starting at ``left``."""
        z = self.zoom
        return (node.info.x - left - SCREEN_CROP + 8) * z, (node.info.y - SCREEN_CROP + 24) * z

    def _arrows(self, draw, parent: Node, kids: list[Node]) -> None:
        """A numbered arrow from Mario now to each future (numbers as on the cards)."""
        z = self.zoom
        left = parent.info.screen_left
        start = self._centre(parent, left)
        badges: list[tuple[float, float]] = []
        for kid in kids:
            colour = DEAD if kid.status == "dead" else (MERGED if kid.status == "duplicate"
                                                        else ACTION_COLOURS[kid.action])
            end = self._centre(kid, left)
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = float(np.hypot(dx, dy))
            r = 7 * z
            if length < 22 * z:
                # This future ends where Mario is now: no room for an arrow, just the number beside him.
                spots = [(end[0] + ox * z, end[1] + oy * z) for ox, oy in
                         ((-16, -14), (16, -14), (-20, 4), (20, 4), (0, -26), (-30, -10), (30, -10))]
                bx, by = next((p for p in spots if all(np.hypot(p[0] - ox, p[1] - oy) > 2.2 * r
                                                       for ox, oy in badges)), spots[-1])
                badges.append((bx, by))
                self._badge(draw, bx, by, r, colour, kid)
                continue
            ux, uy = dx / length, dy / length
            # stop short of the ghost, start clear of Mario
            a = (start[0] + ux * 9 * z, start[1] + uy * 9 * z)
            b = (end[0] - ux * 9 * z, end[1] - uy * 9 * z)
            head = 6 * z
            left_pt = (b[0] - ux * head - uy * head * 0.6, b[1] - uy * head + ux * head * 0.6)
            right_pt = (b[0] - ux * head + uy * head * 0.6, b[1] - uy * head - ux * head * 0.6)
            for fill, extra in (((0, 0, 0, 235), round(2 * z)), (colour + (255,), 0)):
                draw.line([a, b], fill=fill, width=max(2, round(z * 1.1)) + extra)
                draw.polygon([b, left_pt, right_pt], fill=fill, outline=fill)
            # the number, on the arrow, moved along it if another badge is there already
            for t in (0.5, 0.35, 0.65, 0.2, 0.8):
                bx, by = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                if all(np.hypot(bx - ox, by - oy) > 2.2 * r for ox, oy in badges):
                    break
            badges.append((bx, by))
            self._badge(draw, bx, by, r, colour, kid)

    def _badge(self, draw, x, y, r, colour, kid) -> None:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour + (255,), outline=(0, 0, 0, 255),
                     width=max(1, round(self.zoom / 2)))
        draw.text((x, y), str(self.number(kid)), font=self.big, fill=(15, 15, 20), anchor="mm")

    @staticmethod
    def number(node: Node) -> int:
        """1 to 6: the combo's place in the menu, the same on the arrow and on the card."""
        return [byte for _, byte in ACTIONS].index(node.action) + 1

    def _buttons(self, draw, x, y, byte) -> None:
        s = self.s
        for label, bit in _BUTTONS:
            on = bool(byte & bit)
            draw.rounded_rectangle([x, y, x + 24 * s, y + 24 * s], radius=4 * s,
                                   fill=(235, 235, 235) if on else (48, 48, 60))
            draw.text((x + 12 * s, y + 12 * s), label, font=self.small, fill=(20, 20, 26) if on else (95, 95, 110),
                      anchor="mm")
            x += 28 * s

    def _bar(self, draw, x, y, score: Score, grow: float, height: float) -> float:
        g = score.g * self.bar_scale * min(1.0, grow * 2)
        h = score.h * self.bar_scale * max(0.0, min(1.0, grow * 2 - 1))
        draw.rectangle([x, y, x + g, y + height], fill=G_COLOUR)
        if h > 0:
            draw.rectangle([x + g, y, x + g + h, y + height], fill=H_COLOUR)
        return x + g + h

    def _card(self, image, draw, box, node: Node, label: str, grow: float, best: bool, show_numbers: bool):
        s = self.s
        x0, y0, x1, y1 = box
        height = y1 - y0
        draw.rounded_rectangle(box, radius=10 * s, fill=PANEL, outline=BEST if best else (55, 55, 70),
                               width=round(4 * s) if best else 1)
        size = int(height - 12 * s)
        thumb = self._thumb(node, size)
        image.paste(thumb, (int(x0 + 6 * s), int(y0 + 6 * s)))
        tx = x0 + size + 20 * s
        if node.parent is not None:
            r = 15 * s
            colour = DEAD if node.status == "dead" else (MERGED if node.status == "duplicate"
                                                         else ACTION_COLOURS[node.action])
            draw.ellipse([tx, y0 + 21 * s - r, tx + 2 * r, y0 + 21 * s + r], fill=colour)
            draw.text((tx + r, y0 + 21 * s), str(self.number(node)), font=self.big, fill=(15, 15, 20), anchor="mm")
            draw.text((tx + 2 * r + 12 * s, y0 + 21 * s), label, font=self.big, fill=TEXT, anchor="lm")
            self._buttons(draw, x1 - 128 * s, y0 + 9 * s, node.action)
        else:
            draw.text((tx, y0 + 21 * s), label, font=self.big, fill=TEXT, anchor="lm")
        ty = y0 + 46 * s
        if node.status == "dead":
            draw.text((tx, ty + 10 * s), "Mario dies here: thrown away", font=self.font, fill=DEAD, anchor="lm")
            ix, iy = x0 + 6 * s, y0 + 6 * s
            draw.line([(ix, iy), (ix + size, iy + size)], fill=DEAD, width=round(5 * s))
            draw.line([(ix, iy + size), (ix + size, iy)], fill=DEAD, width=round(5 * s))
            return
        if node.status == "duplicate":
            draw.text((tx, ty + 10 * s), "same state as another future: merged", font=self.font, fill=MERGED,
                      anchor="lm")
            return
        if not show_numbers:
            return
        score = self.score(node)
        end = self._bar(draw, tx, ty, score, grow, 20 * s)
        if grow >= 1:
            text = f"f = {score.g:.2f} + {score.h:.2f} = {score.f:.2f} s"
            draw.text((max(end, tx + 160 * s) + 14 * s, ty + 10 * s), text, font=self.font,
                      fill=BEST if best else TEXT, anchor="lm")
        if node.status == "goal":
            draw.text((tx, ty + 38 * s), "reaches the goal!", font=self.font, fill=BEST, anchor="lm")

    def _fan(self, image, draw, parent: Node, kids: list[Node], grow: float, best: Node | None, numbers: bool):
        s = self.s
        x0, y0, x1, y1 = self.fan
        rows = 6
        gap = 8 * s
        card_h = (y1 - y0 - gap * (rows - 1)) / rows
        px1 = x0 + 330 * s
        pmid = (y0 + y1) / 2
        pbox = (x0, pmid - 95 * s, px1, pmid + 95 * s)
        cx0 = x0 + 410 * s
        for i, kid in enumerate(kids):
            cy = y0 + i * (card_h + gap)
            colour = DEAD if kid.status == "dead" else (MERGED if kid.status == "duplicate"
                                                        else ACTION_COLOURS[kid.action])
            draw.line([(px1, pmid), (cx0, cy + card_h / 2)], fill=colour, width=round(3 * s))
            self._card(image, draw, (cx0, cy, x1, cy + card_h), kid, PLAIN[kid.action], grow, kid is best, numbers)
        # the parent: "now", as a taller card with a bigger picture
        draw.rounded_rectangle(pbox, radius=10 * s, fill=PANEL, outline=(235, 235, 235), width=round(3 * s))
        size = int(pbox[3] - pbox[1] - 56 * s)
        image.paste(self._thumb(parent, size), (int(x0 + (330 * s - size) / 2), int(pbox[1] + 8 * s)))
        label = "now" if parent.parent is None else "this future"
        draw.text(((x0 + px1) / 2, pbox[3] - 24 * s), label, font=self.big, fill=TEXT, anchor="mm")
        if parent.parent is not None and numbers:
            score = self.score(parent)
            draw.text(((x0 + px1) / 2, pbox[3] + 22 * s), f"f = {score.f:.2f} s", font=self.font, fill=TEXT,
                      anchor="mm")

    def _tree(self, image, draw, upto: int, current: Node | None, plan: bool, shown_kids: list[Node]):
        s = self.s
        x0, y0, x1, y1 = self.tree_box
        draw.rounded_rectangle(self.tree_box, radius=10 * s, fill=PANEL)
        draw.text((x0 + 20 * s, y0 + 16 * s), "all the futures so far", font=self.font, fill=TEXT)
        draw.text((x0 + 20 * s, y0 + 46 * s), "left = now, right = later", font=self.small, fill=DIM)
        draw.text((x0 + 20 * s, y0 + 72 * s), "faded = waiting its turn", font=self.small, fill=DIM)
        made = [kid for step in self.steps[:upto] for kid in step.children] + shown_kids
        grown = {id(step.node) for step in self.steps[:upto]}
        for node in made:
            if id(node) not in self.points or id(node.parent) not in self.points:
                continue
            a, b = self.points[id(node.parent)], self.points[id(node)]
            if node.status == "dead":
                colour, width = DEAD, 2
            elif id(node) in grown:
                colour, width = ACTION_COLOURS[node.action], 4
            else:
                colour, width = tuple(int(c * 0.45 + bg * 0.55) for c, bg in zip(ACTION_COLOURS[node.action], PANEL)), 2
            draw.line([a, b], fill=colour, width=round(width * s))
            r = 4 * s
            draw.ellipse([b[0] - r, b[1] - r, b[0] + r, b[1] + r], fill=colour)
        if plan:
            path = [self.result.root] + self.result.best.path()
            pts = [self.points[id(n)] for n in path if id(n) in self.points]
            draw.line(pts, fill=(255, 255, 255), width=round(5 * s))
        x, y = self.points[id(self.result.root)]
        draw.ellipse([x - 7 * s, y - 7 * s, x + 7 * s, y + 7 * s], fill=TEXT)
        if current is not None and id(current) in self.points:
            x, y = self.points[id(current)]
            draw.ellipse([x - 13 * s, y - 13 * s, x + 13 * s, y + 13 * s], outline=BEST, width=round(4 * s))

    def _header(self, draw, caption: str, sub: str) -> None:
        s = self.s
        draw.text((24 * s, 18 * s), caption, font=self.caption_font, fill=TEXT)
        draw.text((24 * s, 66 * s), sub, font=self.small, fill=DIM) if sub else None
        # The formula, always visible.
        x = self.size[0] - 24 * s
        parts = [("f", TEXT), (" = ", DIM), ("g", G_COLOUR), (" + ", DIM), ("h", H_COLOUR)]
        width = sum(draw.textlength(t, font=self.caption_font) for t, _ in parts)
        cx = x - width
        for text, colour in parts:
            draw.text((cx, 14 * s), text, font=self.caption_font, fill=colour)
            cx += draw.textlength(text, font=self.caption_font)
        legend = [("g: time spent so far", G_COLOUR), ("h: time still needed, at best", H_COLOUR)]
        lx = x
        for text, colour in reversed(legend):
            w = draw.textlength(text, font=self.small)
            draw.text((lx - w, 64 * s), text, font=self.small, fill=colour)
            lx -= w + 30 * s

    def best_child(self, k: int) -> Node | None:
        """The future of step ``k`` A* liked best: the goal, the one it explored next, or the smallest f.

        Ties go to the newest future, as in the planner.
        """
        kids = self.steps[k].children
        goal = [kid for kid in kids if kid.status == "goal"]
        if goal:
            return goal[0]
        if k + 1 < len(self.steps) and self.steps[k + 1].node in kids:
            return self.steps[k + 1].node
        alive = [(self.score(kid).f, -i, kid) for i, kid in enumerate(kids) if kid.status in ("open", "expanded")]
        return min(alive, key=lambda item: item[:2])[2] if alive else None

    # -- a frame -------------------------------------------------------------------
    def frame(self, k: int, shown: int = 6, grow: float = 1.0, best: bool = False, caption: str = "",
              sub: str = "", numbers: bool = True, plan: bool = False, live: np.ndarray | None = None) -> np.ndarray:
        """Step ``k``: its node and the first ``shown`` futures it made, bars grown to ``grow`` (0..1).

        ``best``: light up the future with the smallest f among them.
        """
        step = self.steps[k]
        kids = step.children[:shown]
        best_node = self.best_child(k) if best else None
        image = Image.new("RGB", self.size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        self._header(draw, caption, sub)
        image.paste(self._game(step.node, kids, best_node, live), self.game_pos)
        self._fan(image, draw, step.node, kids, grow, best_node, numbers)
        self._tree(image, draw, k, step.node, plan, kids)
        return np.asarray(image)
