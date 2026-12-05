"""Uninformed search vs A*, from the same moment of the game, side by side.

Every strategy here runs the *same* loop (``AStarPlanner.search``): take a
node from the frontier, try the 6 button combos from it, put the children
in the frontier. The only difference is which node is taken next:

==============  =======================================  ==============
strategy        grows next                               knows the goal?
==============  =======================================  ==============
breadth-first   the oldest node (fewest moves from now)  no (uninformed)
uniform-cost    the cheapest so far, smallest g          no (uninformed)
greedy          the one that looks closest, smallest h   yes, only h
A*              smallest f = g + h                       yes, g and h
weighted A*     smallest f = g + 2 h                     yes, trusts h more
==============  =======================================  ==============

``run_strategies`` runs them all from one savestate with the same budget,
and ``ComparisonVideo`` grows their trees together, expansion by
expansion, so you can see who wastes effort where.

In each tree, left is now and right is later (one column per combo, the
same scale for all five), and every branch is coloured by the combo it
plays. Solid branches were grown (expanded); faded ones are the frontier,
made but still waiting. Once a strategy reaches the goal, its plan is drawn
white and thick.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from marlio.agents.search.actions import ACTIONS
from marlio.agents.search.astar.planner import AStarPlanner, SearchResult
from marlio.agents.search.display import BACKGROUND, DIM, TEXT, _font, tree_layout
from marlio.agents.search.game import SCREEN_CROP, Game


@dataclass(frozen=True)
class Strategy:
    key: str
    title: str
    rule: str          # one line: what it grows next
    mode: str
    weight: float = 1.0


STRATEGIES = (
    Strategy("bfs", "Breadth-first", "uninformed: grows the oldest node", "bfs"),
    Strategy("ucs", "Uniform-cost (Dijkstra)", "uninformed: grows the smallest g", "ucs"),
    Strategy("greedy", "Greedy best-first", "grows the smallest h (looks closest)", "greedy"),
    Strategy("astar", "A*", "grows the smallest f = g + h", "astar", 1.0),
    Strategy("wastar", "Weighted A* (ours)", "grows the smallest f = g + 2h", "astar", 2.0),
)

# One colour per button combo (same order as ACTIONS).
ACTION_COLOURS = {
    byte: colour for (_, byte), colour in zip(ACTIONS, (
        (76, 154, 255),    # run right
        (255, 159, 28),    # run right + jump
        (255, 210, 63),    # jump
        (154, 160, 166),   # nothing
        (179, 136, 255),   # run left
        (46, 196, 182),    # run left + jump
    ), strict=True)
}
DEAD = (235, 59, 47)
FOUND = (60, 220, 110)
FAILED = (235, 90, 70)


@dataclass
class StrategyRun:
    strategy: Strategy
    result: SearchResult

    @property
    def found(self) -> bool:
        return self.result.reached_goal

    @property
    def plan_frames(self) -> int | None:
        return int(self.result.best.g) if self.found else None

    @property
    def made(self) -> int:
        return len(self.result.nodes) - 1


def run_strategies(game: Game, state: bytes, budget: int, strategies=STRATEGIES,
                   on_done=None) -> list[StrategyRun]:
    """Search from ``state`` with every strategy, the same budget (nodes made) for all."""
    runs = []
    for strategy in strategies:
        planner = AStarPlanner(game, budget=budget, weight=strategy.weight, mode=strategy.mode)
        run = StrategyRun(strategy, planner.search(state))
        runs.append(run)
        if on_done is not None:
            on_done(run)
    return runs


def results_table(runs: list[StrategyRun]) -> str:
    """The results as a Markdown table."""
    best = min((run.plan_frames for run in runs if run.found), default=None)
    lines = ["| Strategy | Reached the goal | Nodes grown | Nodes made | Plan length | Shortest? |",
             "|---|---|---|---|---|---|"]
    for run in runs:
        r = run.result
        plan = f"{run.plan_frames} frames ({len(r.best.path())} moves)" if run.found else "-"
        shortest = ("yes" if run.plan_frames == best else "no") if run.found else "-"
        lines.append(f"| {run.strategy.title} | {'yes' if run.found else 'no, budget used up'} | "
                     f"{r.expanded:,} | {run.made:,} | {plan} | {shortest} |")
    return "\n".join(lines)


def _faded(colour, amount=0.32):
    return tuple(int(b + (c - b) * amount) for c, b in zip(colour, BACKGROUND))


class _TreePanel:
    """One strategy's tree, drawn incrementally as expansions are revealed."""

    def __init__(self, run: StrategyRun, size: tuple[int, int], max_depth: int, scale: float,
                 goal_depth: int | None = None):
        self.run = run
        self.goal_depth = goal_depth
        self.size = size
        self.s = scale
        w, h = size
        self.area = (int(14 * scale), int(62 * scale), w - int(14 * scale), h - int(44 * scale))
        nodes = run.result.nodes
        self.rows = tree_layout(nodes)
        leaves = max((row for _, row in self.rows.values()), default=0) or 1
        x0, y0, x1, y1 = self.area
        self.points = {
            id(node): (x0 + d / max_depth * (x1 - x0), y0 + row / leaves * (y1 - y0))
            for node in nodes for d, row in [self.rows.get(id(node), (None, None))] if d is not None
        }
        # Every node that gets drawn, in the order it appears: a node appears
        # when its parent is grown.
        self.appear = sorted((node for node in nodes[1:] if id(node) in self.points),
                             key=lambda node: node.parent.expanded_at)
        self.grown = sorted((node for node in nodes if node.expanded_at >= 0 and node.parent is not None),
                            key=lambda node: node.expanded_at)
        self.made_at = sorted(node.parent.expanded_at for node in nodes[1:])
        self.canvas = Image.new("RGB", size, BACKGROUND)
        self.draw = ImageDraw.Draw(self.canvas)
        if goal_depth is not None:
            # Where the shortest way through ends: a search must get this deep.
            gx = x0 + goal_depth / max_depth * (x1 - x0)
            for y in range(y0, y1, int(8 * scale)):
                self.draw.line([(gx, y), (gx, y + 4 * scale)], fill=(90, 90, 105), width=1)
            self.draw.text((gx + 4 * scale, y0 - 14 * scale), f"{goal_depth} moves: shortest way through",
                           font=_font(int(10 * scale)), fill=(130, 130, 145))
        self._appeared = 0
        self._grown = 0
        self.step = 0
        self.width = max(1, round(scale))

    def advance(self, step: int) -> None:
        """Reveal every expansion before ``step``."""
        while self._appeared < len(self.appear) and self.appear[self._appeared].parent.expanded_at < step:
            node = self.appear[self._appeared]
            self._appeared += 1
            a, b = self.points[id(node.parent)], self.points[id(node)]
            if node.status == "dead":
                self.draw.line([a, b], fill=_faded(DEAD, 0.7), width=self.width)
                r = 2 * self.s
                self.draw.line([(b[0] - r, b[1] - r), (b[0] + r, b[1] + r)], fill=DEAD, width=self.width)
                self.draw.line([(b[0] - r, b[1] + r), (b[0] + r, b[1] - r)], fill=DEAD, width=self.width)
            else:
                self.draw.line([a, b], fill=_faded(ACTION_COLOURS[node.action]), width=self.width)
        while self._grown < len(self.grown) and self.grown[self._grown].expanded_at < step:
            node = self.grown[self._grown]
            self._grown += 1
            self.draw.line([self.points[id(node.parent)], self.points[id(node)]],
                           fill=ACTION_COLOURS[node.action], width=self.width + 1)
        self.step = step

    def done(self) -> bool:
        return self.step >= self.run.result.expanded + 1

    def image(self) -> Image.Image:
        s = self.s
        image = self.canvas.copy()
        draw = ImageDraw.Draw(image)
        run, result = self.run, self.run.result
        grown = min(self.step, result.expanded)
        finished = self.done()
        if finished and run.found:
            path = result.best.path()
            points = [self.points[id(result.root)]] + [self.points[id(node)] for node in path]
            draw.line(points, fill=(0, 0, 0), width=int(5 * s))
            draw.line(points, fill=(255, 255, 255), width=int(3 * s))
        x, y = self.points[id(result.root)]
        draw.ellipse([x - 3 * s, y - 3 * s, x + 3 * s, y + 3 * s], fill=TEXT)
        big, small = _font(int(15 * s)), _font(int(11 * s))
        draw.text((14 * s, 10 * s), run.strategy.title, font=big, fill=TEXT)
        draw.text((14 * s, 32 * s), run.strategy.rule, font=small, fill=DIM)
        w, h = self.size
        made = bisect.bisect_left(self.made_at, self.step)
        draw.text((14 * s, h - 38 * s), f"grown {grown:,}   made {made:,}", font=small, fill=TEXT)
        if not finished:
            status, colour = "searching...", DIM
        elif run.found:
            status, colour = (f"FOUND after {result.expanded:,} grown: plan {run.plan_frames} frames", FOUND)
        else:
            status, colour = (f"gave up: {run.made:,} futures, no way through", FAILED)
        draw.text((14 * s, h - 20 * s), status, font=small, fill=colour)
        draw.rectangle([0, 0, w - 1, h - 1], outline=(40, 40, 52))
        return image


class ComparisonVideo:
    """Frames of the five trees growing together, plus the game at that moment."""

    def __init__(self, runs: list[StrategyRun], screen: np.ndarray, screen_left: int, root_x: int,
                 goal_x: int, title: str, budget: int, size: tuple[int, int] = (1920, 1080)):
        self.runs = runs
        self.size = size
        self.title = title
        self.budget = budget
        width, height = size
        self.s = width / 1920
        self.header = int(64 * self.s)
        self.footer = int(56 * self.s)
        self.cell = (width // 3, (height - self.header - self.footer) // 2)
        max_depth = max(max((node.depth for node in run.result.nodes), default=1) for run in runs)
        found = [run for run in runs if run.found]
        goal_depth = min((len(run.result.best.path()) for run in found), default=None)
        self.panels = [_TreePanel(run, self.cell, max_depth, self.s, goal_depth) for run in runs]
        self.game = self._game_cell(screen, screen_left, root_x, goal_x)
        self.max_step = max(run.result.expanded for run in runs) + 1

    def _game_cell(self, screen, screen_left, root_x, goal_x) -> Image.Image:
        s = self.s
        cell = Image.new("RGB", self.cell, BACKGROUND)
        zoom = min((self.cell[0] - 20 * s) / 240, (self.cell[1] - 80 * s) / 224)
        game = Image.fromarray(screen).resize((round(240 * zoom), round(224 * zoom)), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(game)
        x = (goal_x - screen_left - SCREEN_CROP + 8) * zoom
        for y in range(0, game.height, round(6 * zoom)):
            draw.line([(x, y), (x, y + 3 * zoom)], fill=(255, 214, 0), width=max(1, round(zoom)))
        left = (self.cell[0] - game.width) // 2
        cell.paste(game, (left, int(62 * s)))
        d = ImageDraw.Draw(cell)
        d.text((14 * s, 10 * s), "The moment every search starts from", font=_font(int(15 * s)), fill=TEXT)
        d.text((14 * s, 32 * s), f"Mario at x {root_x}; goal = dashed line (x {goal_x})",
               font=_font(int(11 * s)), fill=DIM)
        d.rectangle([0, 0, self.cell[0] - 1, self.cell[1] - 1], outline=(40, 40, 52))
        return cell

    def frame(self, step: int) -> np.ndarray:
        s = self.s
        image = Image.new("RGB", self.size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((20 * s, 14 * s), self.title, font=_font(int(24 * s)), fill=TEXT)
        draw.text((self.size[0] - 20 * s, 20 * s),
                  f"nodes grown so far (same for all): {min(step, self.max_step - 1):,}",
                  font=_font(int(16 * s)), fill=TEXT, anchor="ra")
        image.paste(self.game, (0, self.header))
        for i, panel in enumerate(self.panels):
            panel.advance(step)
            position = (i + 1) % 3, (i + 1) // 3
            image.paste(panel.image(), (position[0] * self.cell[0], self.header + position[1] * self.cell[1]))
        # legend
        y = self.size[1] - self.footer + 16 * s
        x = 20 * s
        small = _font(int(13 * s))
        items = [(name, ACTION_COLOURS[byte]) for name, byte in ACTIONS] + [("dies", DEAD)]
        for name, colour in items:
            draw.rectangle([x, y + 2 * s, x + 14 * s, y + 14 * s], fill=colour)
            draw.text((x + 20 * s, y), name, font=small, fill=TEXT)
            x += draw.textlength(name, font=small) + 44 * s
        draw.text((self.size[0] - 20 * s, y), "solid = grown   faded = frontier   white = plan found",
                  font=small, fill=DIM, anchor="ra")
        return np.asarray(image)

    def steps(self, seconds: float, fps: int) -> list[int]:
        """Expansion counts for each video frame: log time, so early steps are visible."""
        frames = max(2, int(seconds * fps))
        steps = [int(np.ceil(self.max_step ** (i / (frames - 1)))) for i in range(frames)]
        return [max(1, step) for step in steps]
