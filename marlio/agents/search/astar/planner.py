"""A* search over the real game, re-planned every few frames.

This follows Robin Baumgarten's A* Mario (Mario AI competition, 2009).
At every decision:

1. Save the game as it is now (the *root*).
2. Grow a tree of futures. A node is the game after a sequence of button
   combos; its children are the same game after each combo of the menu
   (``marlio.agents.search.actions``), held for 4 frames. Every child is
   *played* on the emulator from its parent's savestate, so the tree knows
   exactly what would happen: jumps, enemies, pits.
3. Always grow the most promising node next, the one with the smallest

       f = g + w * h
       g = frames used so far (+ a penalty if Mario got hurt)
       h = frames still needed to reach the goal running at top speed
           = (goal_x - x) / MAX_SPEED

   That is A*: ``g`` is what a path has cost, ``h`` a guess (never too
   high, at ``w = 1``) of what it still costs. ``w`` above 1 (weighted A*)
   trusts the guess more, which finds a good path with far fewer nodes.
4. Stop when a node reaches the goal (the right edge of the screen, or
   the flag), or after ``budget`` nodes. Paths where Mario dies are
   dropped. Without a path to the goal, take the node that got furthest
   and isn't doomed (Mario can still be alive 40 frames later).
5. Play the first combo of that path for real, then search again from the
   new moment. Re-planning every step means the plan always sees the
   newest enemies and fixes itself when something was missed.

Two paths that bring Mario to the same spot at the same speed are the same
for what comes next (nearly: enemies may differ by a frame), so only the
first one is grown. That's the "closed set" of A*, and it keeps the tree
from growing the same jump a hundred ways.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from marlio.agents.search.actions import ACTIONS, FRAMES_PER_ACTION
from marlio.agents.search.game import Game, MarioInfo

# Mario's top speed: running, 2.5 px per frame, sometimes 3. Using 3 keeps
# h from ever overestimating, which is what makes A* find the fastest path.
MAX_SPEED = 3.0
# Getting hit (big -> small) costs as much as this many frames of time.
DAMAGE_PENALTY = 120

# Checking that a fallback node isn't doomed: hold each combo this long.
_R, _L, _A, _B = 0x80, 0x40, 0x01, 0x02
PROBES = (_R | _B, 0, _L | _B, _R | _B | _A)
PROBE_FRAMES = 40
FALLBACK_CANDIDATES = 20

# Exploring when stuck: positions on a grid this many px wide.
EXPLORE_CELL = 16


def explore_cell(info: MarioInfo) -> tuple[int, int]:
    return info.x // EXPLORE_CELL, info.y // EXPLORE_CELL


# RAM: horizontal and vertical speed, the "in the air" state.
_X_SPEED, _Y_SPEED, _FLOAT_STATE = 0x57, 0x9F, 0x1D


@dataclass(eq=False)
class Node:
    """One future of the game: what happens after a sequence of combos."""

    state: bytes
    info: MarioInfo
    g: float                         # cost so far, in frames (+ penalties)
    h: float                         # estimated frames to the goal
    parent: Node | None = None
    action: int = 0                  # the controller byte that led here
    depth: int = 0
    # Mario's (level x, screen y) after every frame from the parent to here,
    # so the visualization draws the real curve of each jump.
    trail: list[tuple[int, int]] = field(default_factory=list)
    status: str = "open"             # open, expanded, dead, duplicate, goal
    expanded_at: int = -1            # when it was grown: 0 for the first node grown, 1 next, ...
    grounded: bool = True            # Mario standing on something (not jumping or falling)

    @property
    def f(self) -> float:
        return self.g + self.h

    def path(self) -> list[Node]:
        """The nodes from the root's child down to this one."""
        nodes, node = [], self
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        return nodes[::-1]


@dataclass
class SearchResult:
    root: Node
    nodes: list[Node]                # every node made, root first
    best: Node                       # the node whose path is followed
    reached_goal: bool
    goal_x: int
    expanded: int

    def plan(self) -> list[int]:
        """The controller bytes of the best path, one per action."""
        return [node.action for node in self.best.path()]


# The order each search strategy grows the frontier in. A* and the others
# are the same loop; only this order differs (see concepts.md):
#   bfs     breadth-first: oldest node first (fewest moves from now)
#   ucs     uniform-cost (Dijkstra): cheapest g first (fewest frames so far)
#   greedy  greedy best-first: smallest h first (looks closest to the goal)
#   astar   A*: smallest f = g + w * h first
MODES = ("bfs", "ucs", "greedy", "astar")


class AStarPlanner:
    """Plans Mario's next moves with A* over savestates.

    ``budget``: most nodes made per decision (each costs ``FRAMES_PER_ACTION``
    emulated frames). ``horizon``: how far right of Mario the goal is, in
    pixels; None (the default) puts it at the right edge of the screen, as
    Baumgarten did: far enough to see every pit and enemy coming, and the
    whole search stays on screen where you can watch it. ``weight``: the
    ``w`` of weighted A*. ``mode``: the search strategy, A* by default; the
    uninformed ones (``bfs``, ``ucs``) and ``greedy`` are there to compare
    against (``scripts/compare_search.py``).
    """

    def __init__(self, game: Game, budget: int = 2000, horizon: int | None = None, weight: float = 2.0,
                 actions: tuple[tuple[str, int], ...] = ACTIONS, frames_per_action: int = FRAMES_PER_ACTION,
                 mode: str = "astar", land_goal: bool = False, retry_budget: int = 0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.game = game
        self.budget = budget
        self.horizon = horizon
        self.weight = weight
        self.actions = [byte for _, byte in actions]
        self.frames = frames_per_action
        # Goal = past the line AND standing on ground (not in mid-air over a
        # gap). Off by default; for levels like 1-3 where the line sits over
        # a gap and a jump that crosses it may never land.
        self.land_goal = land_goal
        # When a search ends without a goal, search again from the same moment
        # with this many futures (0: don't). Costs time only at hard spots.
        self.retry_budget = retry_budget

    def _priority(self, node: Node, order: int) -> tuple:
        """The frontier's sort key: the smallest is grown next. Ties: the newest node."""
        if self.mode == "bfs":
            return (order,)
        if self.mode == "ucs":
            return (node.g, -order)
        if self.mode == "greedy":
            return (node.h, -order)
        return (node.f, -order)

    def _h(self, info: MarioInfo, goal_x: int) -> float:
        if info.cleared:
            return 0.0
        return self.weight * max(0, goal_x - info.x) / MAX_SPEED

    def _key(self, ram, info: MarioInfo, action: int) -> tuple:
        # Rounded to 2 px: closer than that is the same spot for what comes next.
        return (info.x // 2, info.y // 2, int(ram[_X_SPEED]), int(ram[_Y_SPEED]), int(ram[_FLOAT_STATE]),
                action & 1, info.power)

    def _child(self, parent: Node, action: int, goal_x: int, seen: dict) -> Node:
        """Play ``action`` from ``parent`` and make the node for what happens."""
        game = self.game
        game.load(parent.state)
        trail = []
        for _ in range(self.frames):
            game.frame(action)
            step = game.info()
            trail.append((step.x, step.y))
            if step.dead or step.cleared:
                break
        g = parent.g + len(trail)
        if step.power < parent.info.power:
            g += DAMAGE_PENALTY
        child = Node(b"", step, g, self._h(step, goal_x), parent, action, parent.depth + 1, trail)
        if step.dead:
            child.status = "dead"
            return child
        key = self._key(game.ram, step, action)
        if seen.get(key, float("inf")) <= g:
            child.status = "duplicate"
            return child
        seen[key] = g
        child.state = game.save()
        child.grounded = int(game.ram[_FLOAT_STATE]) == 0
        if step.cleared or step.piping:
            # Into a pipe counts as reaching the goal: the level goes on
            # wherever the pipe leads, and the next search starts from there.
            child.status = "goal"
        elif step.x >= goal_x:
            if self.land_goal and not child.grounded:
                # Past the line but still in the air: not a goal yet. Keep
                # growing it until Mario lands (or dies).
                pass
            elif self.land_goal:
                # A landing only counts if Mario can stay there: letting go
                # of the controller must not slide him off the edge.
                child.status = "goal" if self._stays(child) else "open"
            else:
                # Past the goal line, but maybe in mid-air over a pit: only a
                # goal if Mario can stay alive after it.
                child.status = "goal" if self._survives(child) else "dead"
        return child

    def _stays(self, node: Node) -> bool:
        """Does Mario stay alive for ``PROBE_FRAMES`` if nobody touches the controller?"""
        self.game.load(node.state)
        for _ in range(PROBE_FRAMES):
            self.game.frame(0)
            if self.game.info().dead:
                return False
        return True

    def _survives(self, node: Node) -> bool:
        """Can Mario still live a while after ``node``? (Quick probes, not a search.)

        A node in mid-air looks fine to the search until it lands, so the
        furthest node of an unfinished search is often a jump into a pit.
        Holding each of a few combos for ``PROBE_FRAMES`` tells most of those
        apart from real progress.
        """
        for action in PROBES:
            self.game.load(node.state)
            for _ in range(PROBE_FRAMES):
                self.game.frame(action)
            if not self.game.info().dead:
                return True
        return False

    def _fallback(self, root: Node, nodes: list[Node], frontier: list) -> Node:
        """The node to head for when no path reached the goal."""
        alive = [node for node in nodes if node.parent is not None and node.state]
        if self.land_goal:
            # Head for somewhere Mario stands, not for the top of a jump that
            # may never land.
            alive = [node for node in alive if node.grounded]
        alive.sort(key=lambda node: (node.info.x, -node.g), reverse=True)
        for node in alive[:FALLBACK_CANDIDATES]:
            if node.info.x <= root.info.x:
                break
            if self._survives(node):
                return node
        # Nothing got further right and stays alive (stuck at a wall, or
        # every way forward dies): follow the path A* itself finds most
        # promising, so the next search starts from somewhere new.
        candidates = [entry for entry in frontier if entry[2] is not root]
        return min(candidates)[2] if candidates else root

    def explore(self, result: SearchResult, visits: dict[tuple[int, int], int]) -> Node | None:
        """When Mario is stuck: the future that reaches the least-visited spot (and survives).

        A* heads right, so in front of a dead end (1-2's exit, a pipe that
        must be entered from below) it keeps trying the same few spots. This
        picks somewhere new instead, the way Go-Explore does: positions on a
        grid of ``EXPLORE_CELL`` px, counted every frame Mario really played.
        Ties go to the deeper (further) future.
        """
        root = result.root
        candidates = [node for node in result.nodes if node.parent is not None and node.state]
        candidates.sort(key=lambda node: (visits.get(explore_cell(node.info), 0), -node.depth))
        for node in candidates[:FALLBACK_CANDIDATES]:
            if explore_cell(node.info) != explore_cell(root.info) and self._survives(node):
                return node
        return None

    def search(self, state: bytes | None = None, seed: list[int] | None = None,
               banned: set[int] | frozenset = frozenset()) -> SearchResult:
        """Search from ``state`` (default: the game as it is now); see ``_search``.

        ``banned``: controller bytes not to play as the first move.

        With ``retry_budget``, a search that finds no goal is run again with
        that bigger budget before giving up.
        """
        if state is None:
            state = self.game.save()
        result = self._search(state, seed, banned)
        if not result.reached_goal and self.retry_budget > self.budget:
            budget, self.budget = self.budget, self.retry_budget
            try:
                result = self._search(state, seed, banned)
            finally:
                self.budget = budget
        return result

    def _search(self, state: bytes | None = None, seed: list[int] | None = None,
                banned: set[int] | frozenset = frozenset()) -> SearchResult:
        """Search from ``state`` (default: the game as it is now).

        ``seed``: a plan to try first, usually what is left of the previous
        search's plan. Most of the time it still works, so the search only
        has to extend it a little, instead of finding it again.
        """
        game = self.game
        if state is None:
            state = game.save()
        game.load(state)
        info = game.info()
        if self.horizon is None:
            # The right edge of the screen (less a block), at least 6 blocks ahead.
            goal_x = max(info.screen_left + 256 - 16, info.x + 96)
        else:
            goal_x = info.x + self.horizon
        root = Node(state, info, 0.0, self._h(info, goal_x), trail=[(info.x, info.y)])
        nodes = [root]
        counter = itertools.count()     # the order nodes joined the frontier
        frontier: list[tuple[tuple, int, Node]] = [(self._priority(root, 0), next(counter), root)]
        seen: dict[tuple, float] = {}
        best, goal = root, None

        def better(a: Node, b: Node) -> bool:
            # Without a path to the goal, follow the one that got furthest.
            return (a.info.cleared, a.info.x, -a.g) > (b.info.cleared, b.info.x, -b.g)

        def add(child: Node) -> bool:
            """Keep ``child``; True if it should be grown later."""
            nonlocal best, goal
            nodes.append(child)
            if child.status == "goal":
                goal = child
            elif child.status == "open":
                if better(child, best):
                    best = child
                order = next(counter)
                heapq.heappush(frontier, (self._priority(child, order), order, child))
                return True
            return False

        # First follow the seed plan, as far as it still works.
        node = root
        for action in seed or []:
            child = self._child(node, action, goal_x, seen)
            if not add(child) or goal is not None:
                break
            node = child
            node.status = "seed"

        expanded = 0
        while goal is None and frontier and len(nodes) < self.budget:
            _, _, parent = heapq.heappop(frontier)
            parent.status = "expanded"
            parent.expanded_at = expanded
            expanded += 1
            for action in self.actions:
                if parent is root and action in banned:
                    continue
                add(self._child(parent, action, goal_x, seen))
                if goal is not None:
                    break
        if goal is not None:
            best = goal
        else:
            best = self._fallback(root, nodes, frontier)
        return SearchResult(root, nodes, best, goal is not None, goal_x, expanded)
