"""Animating MCTS one simulation at a time: select, expand, roll out, back up.

``scripts/play_mcts.py`` shows the tree MCTS builds before each move; this
slows one search down so each of the four steps of a simulation can be
followed:

1. **select**: from the root, walk down by UCB1 (the table at the bottom
   right shows the root's choice: how good each move has been, plus a bonus
   for the ones tried less);
2. **expand**: try one new combo for 4 frames and add the node;
3. **roll out**: play on with random running jumps, shown as the real game,
   to 20 moves from the root;
4. **back up**: every node on the path gets one more visit and keeps the
   best score seen.

``record_search`` runs a normal ``MCTSPlanner`` search, using the planner's
own expand, rollout policy, scoring and backup, and keeps what each
simulation did (``Simulation``). ``MCTSAnimation`` draws frames from that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from marlio.agents.search.actions import ACTIONS
from marlio.agents.search.compare import ACTION_COLOURS, DEAD, _faded
from marlio.agents.search.display import BACKGROUND, DIM, TEXT, _font, tree_layout
from marlio.agents.search.game import SCREEN_CROP
from marlio.agents.search.mcts.planner import MCTSPlanner, Node, SearchResult

NAMES = dict((byte, name) for name, byte in ACTIONS)
PANEL = (28, 28, 38)
HIGHLIGHT = (255, 255, 255)
SURVIVED = (60, 220, 110)
PICK = (255, 214, 0)
STEPS = ("select", "expand", "roll out", "back up")


@dataclass
class Simulation:
    """What one simulation did."""

    index: int
    path: list[Node]                    # root ... the node that was expanded from (select)
    leaf: Node                          # the new node (or a final node reached by select)
    expanded: bool
    root_ucb: list[tuple[Node, float, float]]   # (root child, scaled Q, exploration bonus) when selecting
    rollout: list[int]                  # the combos played in the rollout
    frames: list[np.ndarray]            # the rollout as the game showed it (every other frame)
    trail: list[tuple[int, int]]        # Mario's (x, y) during the rollout
    died: bool
    end_x: int
    score: float
    stats: dict[int, tuple[int, float]] = field(default_factory=dict)  # node id -> (visits, best) after backup


def record_search(planner: MCTSPlanner, state: bytes, keep_frames: int = 0) -> tuple[SearchResult, list[Simulation]]:
    """Run ``planner.simulations`` simulations from ``state`` and record each.

    ``keep_frames``: keep the game pictures of the first this many rollouts.
    The planner should be fresh (``graft=False`` keeps the tree to one node
    per simulation, which is easier to follow).
    """
    planner.reset()
    planner.root = root = planner._new_root(state)
    planner.low, planner.high = math.inf, -math.inf
    game = planner.game
    sims: list[Simulation] = []
    for i in range(planner.simulations):
        # 1. select (as MCTSPlanner._select, keeping the path and the root's UCB).
        node, path, root_ucb = root, [root], []
        while not node.untried and not node.terminal:
            alive = [kid for kid in node.children if kid.status != "dead"]
            if not alive:
                break
            log_n = math.log(node.visits + 1)
            scored = [(kid, planner._scaled(kid.q(planner.backup)),
                       planner.c * math.sqrt(log_n / (kid.visits + 1))) for kid in alive]
            if node is root:
                root_ucb = scored
            node = max(scored, key=lambda item: item[1] + item[2])[0]
            path.append(node)
        # 2. expand
        expanded = bool(node.untried) and not node.terminal
        leaf = planner._expand(node) if expanded else node
        # 3. roll out (as MCTSPlanner._rollout, keeping pictures and positions).
        frames, trail, combos = [], [], []
        info = leaf.info
        depth = leaf.depth
        if not leaf.terminal:
            game.load(leaf.state)
            for action in planner._rollout_policy(max(0, planner.horizon - leaf.depth)):
                combos.append(action)
                for f in range(planner.frames):
                    game.frame(action)
                    step = game.info()
                    trail.append((step.x, step.y))
                    if i < keep_frames and f % 2 == 0:
                        frames.append(game.screen().copy())
                depth += 1
                info = game.info()
                if info.dead or info.cleared:
                    break
            leaf.rollout = (depth, info.dead)
        score = planner._score(info, root.info.power, depth)
        # 4. back up
        planner._backup(leaf, score)
        sim = Simulation(i, path, leaf, expanded, root_ucb, combos, frames, trail, bool(info.dead), info.x, score)
        stack = [root]
        while stack:
            n = stack.pop()
            sim.stats[id(n)] = (n.visits, n.best_score)
            stack.extend(n.children)
        sims.append(sim)
    nodes, stack = [], [root]
    while stack:
        n = stack.pop()
        nodes.append(n)
        stack.extend(reversed(n.children))
    best = root
    while best.children:
        best = max(best.children, key=lambda kid: (kid.status != "dead", kid.visits, kid.q(planner.backup)))
    return SearchResult(root, nodes, best, planner.simulations, 0, True), sims


class MCTSAnimation:
    """Draws the frames of a recorded MCTS search, one simulation step at a time."""

    def __init__(self, result: SearchResult, sims: list[Simulation], screen: np.ndarray, screen_left: int,
                 title: str, horizon: int, size: tuple[int, int] = (1920, 1080)):
        self.result, self.sims, self.title, self.horizon, self.size = result, sims, title, horizon, size
        self.root = result.root
        self.screen_left = screen_left
        s = self.s = size[0] / 1920
        self.big, self.font, self.small = _font(int(26 * s)), _font(int(20 * s)), _font(int(16 * s))
        self.header = int(56 * s)
        self.steps_h = int(56 * s)
        self.narration_h = int(56 * s)
        top = self.header + self.steps_h + self.narration_h
        self.zoom = 3.2 * s
        self.game_size = (round(240 * self.zoom), round(224 * self.zoom))
        self.game_box = (int(16 * s), top)
        self.right_x = self.game_box[0] + self.game_size[0] + int(16 * s)
        self.tree_box = (self.right_x, top, size[0] - int(16 * s), top + int(520 * s))
        self.table_box = (self.right_x, self.tree_box[3] + int(12 * s), size[0] - int(16 * s), size[1] - int(16 * s))
        self.base = Image.fromarray(screen).resize(self.game_size, Image.Resampling.NEAREST)
        self.rollouts = self.base.copy()        # every rollout so far, faded, over the root picture
        self._drawn_rollouts = 0
        # The tree, laid out once from the whole search so nothing moves.
        rows = tree_layout(result.nodes)
        max_depth = max(d for d, _ in rows.values()) or 1
        leaves = max(r for _, r in rows.values()) or 1
        x0, y0, x1, y1 = self.tree_box
        ax0, ay0 = x0 + 24 * s, y0 + 44 * s
        self.tree_x1 = x0 + (x1 - x0) * 0.42      # tree columns; rollouts go on to the right edge
        self.roll_x1 = x1 - 60 * s
        ay1 = y1 - 18 * s
        self.points = {key: (ax0 + d / max_depth * (self.tree_x1 - ax0), ay0 + r / leaves * (ay1 - ay0))
                       for key, (d, r) in rows.items()}
        self.created = {id(self.root): -1}
        for sim in sims:
            self.created.setdefault(id(sim.leaf), sim.index)

    # -- coordinates -------------------------------------------------------------
    def _gx(self, x: float) -> float:
        return (x - self.screen_left - SCREEN_CROP + 8) * self.zoom

    def _gy(self, y: float) -> float:
        # y is the top of big Mario's 32 px box; small Mario's middle is 24 px down.
        return (y - SCREEN_CROP + 24) * self.zoom

    def _commit_rollouts(self, upto: int) -> None:
        draw = ImageDraw.Draw(self.rollouts)
        while self._drawn_rollouts < upto:
            sim = self.sims[self._drawn_rollouts]
            self._drawn_rollouts += 1
            self._draw_trail(draw, sim, 0.5)

    def _draw_trail(self, draw, sim: Simulation, fade: float, upto: int | None = None) -> None:
        # From where the leaf's parent left Mario, through the leaf's move, then the rollout.
        leaf = sim.leaf
        start = leaf.parent.trail[-1] if leaf.parent is not None else (self.root.info.x, self.root.info.y)
        path = [start, *leaf.trail, *(sim.trail[:upto] if upto is not None else sim.trail)]
        points = [(self._gx(x), self._gy(y)) for x, y in path]
        colour = _faded(DEAD if sim.died else SURVIVED, fade)
        width = max(1, round(self.zoom * (0.5 if fade < 1 else 0.9)))
        if len(points) > 1:
            draw.line(points, fill=colour, width=width)
        if sim.died and (upto is None or upto >= len(sim.trail)):
            x, y = points[-1]
            r = 3 * self.zoom
            draw.line([(x - r, y - r), (x + r, y + r)], fill=colour, width=width + 1)
            draw.line([(x - r, y + r), (x + r, y - r)], fill=colour, width=width + 1)

    def _stats(self, k: int, node: Node) -> tuple[int, float]:
        """(visits, best score) of ``node`` after simulation ``k`` (before any: zeros)."""
        if k < 0:
            return 0, -math.inf
        return self.sims[k].stats.get(id(node), (0, -math.inf))

    def progress(self, score: float) -> str:
        if score == -math.inf:
            return "-"
        return f"{score - self.root.info.x:+.0f}"

    # -- a frame ---------------------------------------------------------------------
    def frame(self, k: int, phase: str, narration: str, t: float = 1.0, live: np.ndarray | None = None,
              backed: int | None = None, decision: bool = False, rollout_upto: int | None = None) -> np.ndarray:
        """Simulation ``k`` (from 0) in ``phase`` (one of ``STEPS``, or "done"), ``t`` from 0 to 1 within it.

        ``live``: a game picture to show (the rollout being played).
        ``backed``: in "back up", how many nodes of the path (from the
        bottom) have been updated. ``decision``: highlight the move MCTS plays.
        """
        s = self.s
        sim = self.sims[k] if k >= 0 else None
        # Stats shown: before this simulation's backup, unless it is done.
        shown = k if phase in ("done",) else k - 1
        self._commit_rollouts(max(0, k if phase != "done" else k + 1))
        image = Image.new("RGB", self.size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((20 * s, 14 * s), self.title, font=self.big, fill=TEXT)
        draw.text((self.size[0] - 20 * s, 18 * s), f"simulation {max(k, 0) + 1} of {len(self.sims)}",
                  font=self.font, fill=TEXT, anchor="ra")
        # The four steps, the current one lit.
        y = self.header
        w = (self.size[0] - 32 * s) / 4
        for i, name in enumerate(STEPS):
            box = [16 * s + i * w + 4 * s, y, 16 * s + (i + 1) * w - 4 * s, y + self.steps_h - 10 * s]
            active = phase == name
            draw.rectangle(box, fill=(70, 90, 170) if active else PANEL)
            draw.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), f"{i + 1}. {name.upper()}",
                      font=self.font, fill=TEXT if active else DIM, anchor="mm")
        ny = self.header + self.steps_h
        draw.rectangle([16 * s, ny, self.size[0] - 16 * s, ny + self.narration_h - 10 * s], fill=PANEL)
        draw.text((30 * s, ny + (self.narration_h - 10 * s) / 2), narration, font=self.font, fill=TEXT, anchor="lm")
        image.paste(self._game(sim, phase, live, rollout_upto), self.game_box)
        self._tree(draw, k, sim, phase, t, backed, decision)
        self._table(draw, k, sim, phase, shown, backed, decision)
        return np.asarray(image)

    def _game(self, sim, phase, live, rollout_upto) -> Image.Image:
        if live is not None:
            return Image.fromarray(live).resize(self.game_size, Image.Resampling.NEAREST)
        image = self.rollouts.copy()
        draw = ImageDraw.Draw(image)
        if sim is not None and phase in ("roll out", "back up"):
            self._draw_trail(draw, sim, 1.0, rollout_upto)
        if sim is not None and phase != "done":
            # The tree part of the simulation: the selected path and the new move.
            nodes = sim.path[1:] + ([sim.leaf] if sim.expanded else [])
            for node in nodes:
                start = node.parent.trail[-1] if node.parent is not None else node.trail[0]
                pts = [(self._gx(x), self._gy(y)) for x, y in [start, *node.trail]]
                colour = DEAD if node.status == "dead" else ACTION_COLOURS[node.action]
                if node is sim.leaf and phase == "select":
                    continue
                draw.line(pts, fill=colour, width=max(2, round(self.zoom)))
        return image

    # -- the tree ------------------------------------------------------------------------
    def _tree(self, draw, k, sim, phase, t, backed, decision) -> None:
        s = self.s
        x0, y0, x1, y1 = self.tree_box
        draw.rectangle(self.tree_box, fill=PANEL)
        draw.text((x0 + 12 * s, y0 + 8 * s), "the tree: left = now, one column per move; "
                  "bigger circle = more visits", font=self.small, fill=DIM)
        draw.text((x1 - 12 * s, y0 + 8 * s), "dotted: rollouts (random play)", font=self.small, fill=DIM, anchor="ra")
        visible = (k if phase != "select" else k - 1) if k >= 0 else -1
        on_path = {id(n) for n in (sim.path if sim is not None else [])}
        if sim is not None and phase != "select":
            on_path.add(id(sim.leaf))
        stats_k = k if phase == "done" else k - 1
        updated = set()
        if sim is not None and phase == "back up" and backed is not None:
            chain = (sim.path + ([sim.leaf] if sim.expanded else []))[::-1]
            updated = {id(n) for n in chain[:backed]}
        nodes = [n for n in self.result.nodes if self.created.get(id(n), 10**9) <= visible]
        # rollouts, faded, from leaves
        for n in nodes:
            if n.rollout is None or id(n) not in self.points:
                continue
            if any(self.created.get(id(kid), 10**9) <= visible for kid in n.children):
                continue
            if sim is not None and n is sim.leaf and phase in ("expand",):
                continue
            px, py = self.points[id(n)]
            end = self.tree_x1 + (self.roll_x1 - self.tree_x1) * max(0, n.rollout[0] - n.depth) / self.horizon
            current = sim is not None and n is sim.leaf and phase in ("roll out", "back up")
            if current and phase == "roll out":
                end = px + (end - px) * t
            colour = DEAD if n.rollout[1] else SURVIVED
            colour = colour if current else _faded(colour, 0.35)
            for dot in np.arange(px + 6 * s, end, 7 * s):
                draw.line([(dot, py), (dot + 3 * s, py)], fill=colour, width=max(1, round(2 * s)))
            if n.rollout[1] and (not current or t >= 1):
                r = 4 * s
                draw.line([(end - r, py - r), (end + r, py + r)], fill=colour, width=max(1, round(2 * s)))
                draw.line([(end - r, py + r), (end + r, py - r)], fill=colour, width=max(1, round(2 * s)))
        # edges
        for n in nodes[1:]:
            a, b = self.points[id(n.parent)], self.points[id(n)]
            colour = DEAD if n.status == "dead" else ACTION_COLOURS[n.action]
            highlight = id(n) in on_path and phase != "done"
            if decision and n.parent is self.root and self._decision() is n:
                highlight = True
            width = round((5 if highlight else 2) * s)
            draw.line([a, b], fill=colour if highlight else _faded(colour, 0.6), width=width)
        # nodes
        root_visits = max(1, self._stats(stats_k, self.root)[0])
        for n in nodes:
            x, y = self.points[id(n)]
            visits = self._stats(stats_k, n)[0]
            r = (4 + 10 * math.sqrt(visits / root_visits)) * s
            if n is self.root:
                r = 14 * s
            colour = DEAD if n.status == "dead" else (TEXT if n is self.root else ACTION_COLOURS[n.action])
            new = sim is not None and n is sim.leaf and phase == "expand"
            if new:
                r *= 0.4 + 0.6 * min(1.0, t * 2)
            outline = HIGHLIGHT if (id(n) in on_path and phase != "done") or new else None
            if id(n) in updated:
                outline = PICK
                r += 3 * s
            draw.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline=outline,
                         width=max(1, round(3 * s)) if outline else 0)
        rx, ry = self.points[id(self.root)]
        draw.text((rx - 18 * s, ry), "now", font=self.small, fill=DIM, anchor="rm")

    def _decision(self) -> Node | None:
        kids = self.root.children
        alive = [kid for kid in kids if kid.status != "dead"] or kids
        return max(alive, key=lambda kid: (kid.visits, kid.best_score)) if alive else None

    # -- the table of the root's moves ---------------------------------------------------
    def _table(self, draw, k, sim, phase, shown, backed, decision) -> None:
        s = self.s
        x0, y0, x1, y1 = self.table_box
        draw.rectangle(self.table_box, fill=PANEL)
        ucb = {id(kid): (q, bonus) for kid, q, bonus in (sim.root_ucb if sim is not None else [])}
        selecting = phase == "select" and bool(ucb)
        title = ("the root's choice: UCB = how good (best score, 0..1) + bonus for rarely tried"
                 if selecting else "the root's 6 moves: visits and best score (px of progress)")
        draw.text((x0 + 12 * s, y0 + 8 * s), title, font=self.small, fill=DIM)
        stats_k = k if phase == "done" else k - 1
        if phase == "back up" and backed is not None and sim is not None:
            chain = (sim.path + ([sim.leaf] if sim.expanded else []))[::-1]
            if backed >= len(chain) - 1:
                stats_k = k          # the root's children are updated by now
        cols = (x0 + 16 * s, x0 + 240 * s, x0 + 500 * s, x0 + 620 * s, x0 + 740 * s, x0 + 860 * s)
        heads = ("move", "visits", "best", "how good", "bonus", "UCB") if selecting else ("move", "visits", "best")
        hy = y0 + 32 * s
        for col, head in zip(cols, heads):
            draw.text((col, hy), head, font=self.small, fill=DIM)
        children = {kid.action: kid for kid in self.root.children if self.created.get(id(kid), 10**9) <= k}
        pick = None
        if selecting:
            pick = max(sim.root_ucb, key=lambda item: item[1] + item[2])[0]
        if decision:
            pick = self._decision()
        row_h = (y1 - hy - 30 * s) / 6
        root_visits = max(1, self._stats(stats_k, self.root)[0])
        for i, (name, byte) in enumerate(ACTIONS):
            y = hy + 26 * s + i * row_h
            kid = children.get(byte)
            colour = ACTION_COLOURS[byte]
            draw.rectangle([cols[0], y + 4 * s, cols[0] + 14 * s, y + 18 * s], fill=colour)
            fill = TEXT if kid is not None else DIM
            if kid is not None and kid is pick:
                draw.rectangle([x0 + 6 * s, y, x1 - 6 * s, y + row_h - 4 * s], outline=PICK, width=max(1, round(2 * s)))
            draw.text((cols[0] + 24 * s, y + 2 * s), name, font=self.font, fill=fill)
            if kid is None:
                draw.text((cols[1], y + 2 * s), "not tried yet", font=self.small, fill=DIM)
                continue
            visits, best = self._stats(stats_k, kid)
            bar = (cols[2] - cols[1] - 70 * s) * visits / root_visits
            draw.rectangle([cols[1], y + 6 * s, cols[1] + bar, y + 18 * s], fill=_faded(colour, 0.8))
            draw.text((cols[1] + bar + 8 * s, y + 2 * s), str(visits), font=self.font, fill=fill)
            dead = kid.status == "dead"
            draw.text((cols[2], y + 2 * s), "dies" if dead else self.progress(best), font=self.font,
                      fill=DEAD if dead else fill)
            if selecting and id(kid) in ucb:
                q, bonus = ucb[id(kid)]
                draw.text((cols[3], y + 2 * s), f"{q:.2f}", font=self.font, fill=fill)
                draw.text((cols[4], y + 2 * s), f"+{bonus:.2f}", font=self.font, fill=fill)
                draw.text((cols[5], y + 2 * s), f"= {q + bonus:.2f}", font=self.font,
                          fill=PICK if kid is pick else fill)
