"""Monte Carlo Tree Search over the real game, re-planned every move.

A* needs a guess of how far the goal is (``h``) and grows the future that
looks best by that guess. MCTS needs no guess: it finds out how good a move
is by *playing on* after it, many times, and seeing how it ends. Every
**simulation** has four steps:

1. **Select.** Walk down the tree from the root (the game now). At each
   node pick the child with the highest UCB1 score

       UCB1 = Q + c * sqrt(ln N_parent / N_child)

   ``Q`` is how good the child's futures turned out (scaled to 0..1),
   ``N`` how often each was visited. The first term *exploits* moves that
   worked; the second *explores* moves tried rarely. ``c`` sets the mix.
2. **Expand.** At the first node that still has an untried combo, try one:
   play it for 4 frames from that node's savestate and add the child.
3. **Roll out.** From the new child, play on with a cheap default policy
   (run right, with random jumps of random height) until the simulation
   is ``horizon`` moves from the root, or Mario dies. Score where it ended:
   Mario's x, minus a penalty for dying or getting hurt, plus a bonus for
   the flag. These are the same terms as ``marlio/fitness.py``, in pixels.
4. **Back up.** Walk back to the root, adding the score to every node on
   the way: its visit count goes up by 1 and its ``Q`` moves toward the
   score.

After ``simulations`` of these, play the root's most-visited child (the
move MCTS trusted most), keep the subtree under it, and search again from
there. The tree is never thrown away: each move starts with the work of
the last one.

Mario specifics, following *Monte Mario* (Jacobsen, Greve & Togelius, 2014):

* Combos are held 4 frames (macro actions), from the same menu as A*.
* A child where Mario dies is final: it gets the death score and is never
  grown. A node whose combos all lead to death is dead too, so selection
  stops going there (this is how the tree "learns" that a pit is a pit).
* ``backup="max"`` keeps the *best* score found under each node instead of
  the average. The game is deterministic, so a future that worked once will
  work again; the average is too pessimistic when most random rollouts
  from a good move still die. ``"mean"`` is the textbook version.
* Scores are scaled to 0..1 by the lowest and highest seen so far (as
  MuZero does), so ``c`` doesn't depend on how many pixels a level has.

**With a network** (``net=``, see ``marlio/agents/alphazero/``), two steps
change, the AlphaZero way; without one, everything above stays exactly as it is:

* **Select** uses PUCT instead of UCB1:

      PUCT = Q + c_puct * P * sqrt(N_parent) / (1 + N_child)

  ``P`` is the network's *policy* for that combo: how promising it looks
  before trying it. Combos not tried yet compete too (with the parent's
  ``Q`` a little lowered, ``FPU_REDUCTION``), so a node isn't forced to
  try all 6 combos before going deeper: the likely ones go first.
* **Roll out** is replaced by the network's *value*: a new node is scored
  as its x (minus the death and damage penalties, plus the flag bonus) plus
  the progress the network expects from there. One guess (~0.1 ms)
  instead of up to 80 frames of random play. ``rollout_mix`` (0..1) blends
  a rollout back in, as AlphaGo did while its value was still weak.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from marlio.agents.search.actions import ACTIONS, FRAMES_PER_ACTION
from marlio.agents.search.game import Game, MarioInfo

# Score terms, in pixels of progress (see marlio/fitness.py).
DEATH_PENALTY = 400
DAMAGE_PENALTY = 200
FLAG_BONUS = 2000
EARLY_BONUS = 12        # per move to spare when reaching the flag (top speed: 3 px x 4 frames)
FPU_REDUCTION = 0.1     # with a network: an untried combo's Q is the parent's, this much lower (0..1 scale)

_R, _L, _A, _B = 0x80, 0x40, 0x01, 0x02
RUN, RUN_JUMP = _R | _B, _R | _B | _A
_FLOAT_STATE = 0x1D


@dataclass(eq=False)
class Node:
    """One future of the game in the MCTS tree."""

    state: bytes
    info: MarioInfo
    parent: Node | None = None
    action: int = 0                  # the controller byte that led here
    depth: int = 0                   # moves from the current root
    trail: list[tuple[int, int]] = field(default_factory=list)
    children: list[Node] = field(default_factory=list)
    untried: list[int] = field(default_factory=list)
    visits: int = 0
    total: float = 0.0               # sum of scores (mean backup)
    best_score: float = -math.inf    # best score seen below (max backup)
    terminal: bool = False           # dead or cleared: nothing to grow
    status: str = "open"             # open, expanded, dead, goal (for the display)
    grounded: bool = True
    # The rollout played from here: (moves from the root it reached, Mario died).
    rollout: tuple[int, bool] | None = None
    # With a network: the last-4 grids that led here, the network's policy
    # over the planner's actions, and its value (progress to come, in px).
    history: tuple | None = None
    prior: np.ndarray | None = None
    clean_prior: np.ndarray | None = None   # the policy before root noise was added
    value: float = 0.0

    def q(self, backup: str) -> float:
        if self.visits == 0:
            return 0.0
        return self.best_score if backup == "max" else self.total / self.visits

    def path(self) -> list[Node]:
        """The nodes from the root's child down to this one."""
        nodes, node = [], self
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        return nodes[::-1]


@dataclass
class SearchResult:
    """One MCTS decision, in the shape ``SearchDisplay`` and ``LevelMap`` draw."""

    root: Node
    nodes: list[Node]                # every node in the tree, root first
    best: Node                       # the end of the most-visited path
    simulations: int                 # simulations run this move
    rollout_frames: int              # frames played in rollouts this move
    reached_goal: bool = False       # a simulation found the flag (or a way that survives the horizon)
    goal_x: int | None = None        # MCTS has no goal line

    def plan(self) -> list[int]:
        return [node.action for node in self.best.path()]

    def visit_policy(self, actions: list[int]) -> np.ndarray:
        """How the root's visits split over ``actions`` (sums to 1): the policy target for training."""
        visits = {kid.action: kid.visits for kid in self.root.children}
        counts = np.array([visits.get(action, 0) for action in actions], np.float32)
        return counts / counts.sum() if counts.sum() else np.full(len(actions), 1 / len(actions), np.float32)


class MCTSPlanner:
    """Plans Mario's next move with Monte Carlo Tree Search over savestates.

    ``simulations``: simulations per move. ``horizon``: how many moves (of 4
    frames) from the root every simulation looks, tree part plus rollout.
    ``c``: the exploration constant of UCB1. ``backup``: "max" or "mean".
    ``seed``: for the random rollouts, so a run can be repeated exactly.

    ``net``: a ``PolicyValueNet`` to guide the search (PUCT with its policy,
    its value instead of rollouts); ``None`` is plain MCTS. ``c_puct``: the
    PUCT exploration constant. ``rollout_mix``: with a network, how much of a
    random rollout to blend into each new node's score (0 = value only).
    With a network, ``simulations=0`` plays the network alone: the move its
    policy likes best, no search.
    """

    def __init__(self, game: Game, simulations: int = 100, horizon: int = 20, c: float = 0.5,
                 backup: str = "max", actions: tuple[tuple[str, int], ...] = ACTIONS,
                 frames_per_action: int = FRAMES_PER_ACTION, seed: int = 0, graft: bool = True,
                 net=None, c_puct: float = 1.5, rollout_mix: float = 0.0, root_noise: float = 0.0,
                 noise_alpha: float = 0.3):
        if backup not in ("max", "mean"):
            raise ValueError(f"backup must be max or mean, got {backup!r}")
        self.game = game
        self.simulations = simulations
        self.horizon = horizon
        self.c = c
        self.backup = backup
        self.actions = [byte for _, byte in actions]
        self.frames = frames_per_action
        self.random = random.Random(seed)
        # Add record-breaking rollouts to the tree (see ``_graft``).
        self.graft = graft
        self._last_rollout: list[int] = []
        self.low, self.high = math.inf, -math.inf   # scores seen, to scale Q to 0..1
        self.root: Node | None = None
        self.net = net
        self.c_puct = c_puct
        self.rollout_mix = rollout_mix
        # Self-play exploration (AlphaZero): mix random Dirichlet noise into the
        # root's policy, so the search sometimes looks at moves the network dislikes.
        self.root_noise, self.noise_alpha = root_noise, noise_alpha
        self.noise = np.random.default_rng(seed)
        if net is not None and tuple(net.actions) != tuple(self.actions):
            raise ValueError("the network's actions don't match the planner's menu")

    # -- the network --------------------------------------------------------------
    def _evaluate(self, node: Node, parent_history) -> None:
        """Give a node that was just played (the emulator is at it) its history, policy and value."""
        if self.net is None:
            return
        from marlio.agents.alphazero import features

        ram = self.game.ram
        node.history = features.push(parent_history, ram)
        if not node.terminal:
            node.prior, node.value = self.net.predict(features.encode(node.history, ram))

    def _puct_pick(self, node: Node) -> tuple[Node | None, int | None]:
        """PUCT over a node's live children and untried combos: (child, None) or (None, combo)."""
        sqrt_n = math.sqrt(node.visits + 1)
        fpu = self._scaled(node.q(self.backup)) - FPU_REDUCTION if node.visits else 0.5
        index = {action: i for i, action in enumerate(self.actions)}
        best, best_score = (None, None), -math.inf
        for child in node.children:
            if child.status == "dead":
                continue
            score = self._scaled(child.q(self.backup)) + self.c_puct * node.prior[index[child.action]] * sqrt_n / (1 + child.visits)
            if score > best_score:
                best, best_score = (child, None), score
        for action in node.untried:
            score = fpu + self.c_puct * node.prior[index[action]] * sqrt_n
            if score > best_score:
                best, best_score = (None, action), score
        return best

    # -- scoring ------------------------------------------------------------
    def _score(self, info: MarioInfo, start_power: int, depth: int) -> float:
        """How good the end of a simulation is, in pixels. ``depth``: moves from the root."""
        score = float(info.x)
        if info.dead:
            score -= DEATH_PENALTY
        if info.power < start_power:
            score -= DAMAGE_PENALTY
        if info.cleared:
            # Sooner is better: once several ways reach the flag, they'd all
            # score the same and MCTS would dawdle in front of it.
            score += FLAG_BONUS + EARLY_BONUS * max(0, self.horizon - depth)
        return score

    def _scaled(self, value: float) -> float:
        if self.high <= self.low:
            return 0.5
        return (value - self.low) / (self.high - self.low)

    # -- the four steps -------------------------------------------------------
    def _select(self, node: Node) -> Node | tuple[Node, int]:
        """Step 1: walk down by UCB1 to a node with an untried combo (or a final one).

        With a network: walk down by PUCT, and return ``(node, combo)`` when
        PUCT picks a combo not tried yet there.
        """
        if self.net is not None:
            while not node.terminal:
                child, action = self._puct_pick(node)
                if action is not None:
                    return node, action
                if child is None:
                    return node
                node = child
            return node
        while not node.untried and not node.terminal:
            alive = [child for child in node.children if child.status != "dead"]
            if not alive:
                return node
            log_n = math.log(node.visits + 1)
            node = max(alive, key=lambda child: self._scaled(child.q(self.backup))
                       + self.c * math.sqrt(log_n / (child.visits + 1)))
        return node

    def _expand(self, node: Node, action: int | None = None) -> Node:
        """Step 2: play one untried combo from ``node`` (``action``, or a random one) and add the child."""
        if action is None:
            action = node.untried.pop(self.random.randrange(len(node.untried)))
        else:
            node.untried.remove(action)
        game = self.game
        game.load(node.state)
        trail = []
        for _ in range(self.frames):
            game.frame(action)
            info = game.info()
            trail.append((info.x, info.y))
            if info.dead or info.cleared:
                break
        child = Node(game.save(), info, node, action, node.depth + 1, trail)
        child.grounded = int(game.ram[_FLOAT_STATE]) == 0
        if info.dead:
            child.terminal, child.status = True, "dead"
        elif info.cleared:
            child.terminal, child.status = True, "goal"
        else:
            child.untried = list(self.actions)
        self._evaluate(child, node.history)
        node.children.append(child)
        if node.status == "open":
            node.status = "expanded"
        return child

    def _rollout_policy(self, moves: int) -> list[int]:
        """The default policy: run right, jumping now and then, each jump held 1-6 moves.

        Holding A longer makes Mario jump higher, so random jump lengths let
        the rollouts find both the short hop over a Goomba and the tall jump
        onto a pipe.
        """
        plan = []
        while len(plan) < moves:
            plan += [RUN] * self.random.randint(0, 4)
            plan += [RUN_JUMP] * self.random.randint(1, 6)
        return plan[:moves]

    def _graft(self, node: Node, actions: list[int], score: float) -> None:
        """Add a rollout's moves to the tree as a branch below ``node``.

        A rollout that beats every score so far found something the tree
        doesn't hold yet (often a precise jump, like the one onto the
        flagpole). With only the score backed up, the tree would have to
        find those moves again by chance; grafting them in keeps them.
        """
        for action in actions:
            if node.terminal or action not in node.untried:
                return
            node.untried.remove(action)
            self.game.load(node.state)
            trail = []
            for _ in range(self.frames):
                self.game.frame(action)
                info = self.game.info()
                trail.append((info.x, info.y))
                if info.dead or info.cleared:
                    break
            child = Node(self.game.save(), info, node, action, node.depth + 1, trail)
            child.grounded = int(self.game.ram[_FLOAT_STATE]) == 0
            child.visits, child.total, child.best_score = 1, score, score
            if info.dead:
                child.terminal, child.status = True, "dead"
            elif info.cleared:
                child.terminal, child.status = True, "goal"
            else:
                child.untried = list(self.actions)
            self._evaluate(child, node.history)
            node.children.append(child)
            if node.status == "open":
                node.status = "expanded"
            node = child

    def _rollout(self, node: Node) -> tuple[float, int]:
        """Step 3: play on from ``node`` to the horizon; (score, frames played)."""
        start_power = self.root.info.power
        if node.terminal:
            return self._score(node.info, start_power, node.depth), 0
        game = self.game
        game.load(node.state)
        info, frames, depth = node.info, 0, node.depth
        self._last_rollout = []
        for action in self._rollout_policy(max(0, self.horizon - node.depth)):
            self._last_rollout.append(action)
            for _ in range(self.frames):
                game.frame(action)
            frames += self.frames
            depth += 1
            info = game.info()
            if info.dead or info.cleared:
                break
        node.rollout = (depth, info.dead)
        return self._score(info, start_power, depth), frames

    def _leaf_score(self, node: Node) -> tuple[float, int]:
        """Step 3 with a network: the node's own score plus the progress the network expects.

        ``rollout_mix`` > 0 blends in a random rollout's score as well.
        """
        own = self._score(node.info, self.root.info.power, node.depth)
        if node.terminal:
            return own, 0
        score = own + node.value
        if self.rollout_mix <= 0:
            return score, 0
        rolled, frames = self._rollout(node)
        return self.rollout_mix * rolled + (1 - self.rollout_mix) * score, frames

    def _backup(self, node: Node, score: float) -> None:
        """Step 4: add the score to every node from ``node`` up to the root."""
        self.low, self.high = min(self.low, score), max(self.high, score)
        child = None
        while node is not None:
            node.visits += 1
            node.total += score
            node.best_score = max(node.best_score, score)
            # A node whose every combo has been tried and leads to death is dead.
            if (child is not None and child.status == "dead" and not node.untried
                    and node.children and all(kid.status == "dead" for kid in node.children)
                    and node.parent is not None):
                node.status, node.terminal = "dead", True
            child, node = node, node.parent

    # -- one decision -----------------------------------------------------------
    def _new_root(self, state: bytes) -> Node:
        self.game.load(state)
        info = self.game.info()
        root = Node(state, info, trail=[(info.x, info.y)], untried=list(self.actions))
        root.grounded = int(self.game.ram[_FLOAT_STATE]) == 0
        self._evaluate(root, None)
        return root

    def advance(self, action: int, state: bytes) -> None:
        """The game moved on by ``action``: keep the subtree under it as the next root.

        ``state`` is the game after the move. The child's own savestate is
        the same moment (the emulator is deterministic), but the bytes can
        differ in parts that don't matter (the sound buffer), so the real
        one replaces it.
        """
        child = None
        if self.root is not None:
            child = next((kid for kid in self.root.children if kid.action == action), None)
        if child is None or child.terminal:
            self.root = None
            return
        child.state = state
        child.parent, child.action, child.trail = None, 0, child.trail[-1:]
        self.root = child
        stack = [(child, 0)]
        while stack:            # depths are counted from the new root
            node, depth = stack.pop()
            node.depth = depth
            stack.extend((kid, depth + 1) for kid in node.children)

    def reset(self) -> None:
        self.root = None

    def search(self, state: bytes | None = None, banned: set[int] | frozenset = frozenset()) -> SearchResult:
        """Run ``simulations`` simulations from ``state`` (default: the game now).

        ``banned``: combos not to play as the first move (used when a
        whole-level rewind forbids a move that led to death).
        """
        if state is None:
            state = self.game.save()
        if self.root is None or self.root.state != state:
            self.root = self._new_root(state)
            self.low, self.high = math.inf, -math.inf
        root = self.root
        if self.net is not None and self.root_noise > 0 and root.prior is not None:
            if root.clean_prior is None:
                root.clean_prior = root.prior
            noise = self.noise.dirichlet([self.noise_alpha] * len(self.actions))
            root.prior = (1 - self.root_noise) * root.clean_prior + self.root_noise * noise
        if banned:
            root.untried = [action for action in root.untried if action not in banned]
            root.children = [kid for kid in root.children if kid.action not in banned]
        rollout_frames = 0
        for _ in range(self.simulations):
            leaf = self._select(root)
            if self.net is not None:
                if isinstance(leaf, tuple):
                    leaf = self._expand(*leaf)
                record = root.best_score
                score, frames = self._leaf_score(leaf)
                rollout_frames += frames
                if self.graft and frames and score > record and not leaf.terminal:
                    self._graft(leaf, self._last_rollout, score)
                self._backup(leaf, score)
                continue
            if leaf.untried and not leaf.terminal:
                leaf = self._expand(leaf)
            record = root.best_score
            score, frames = self._rollout(leaf)
            rollout_frames += frames
            if self.graft and score > record and not leaf.terminal:
                self._graft(leaf, self._last_rollout, score)
            self._backup(leaf, score)

        # The most-visited path: the moves MCTS trusts, from the root down.
        best = root
        while best.children:
            alive = [kid for kid in best.children if kid.status != "dead"] or best.children
            best = max(alive, key=lambda kid: (kid.visits, kid.q(self.backup)))
        nodes, stack = [], [root]
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(reversed(node.children))
        safe = any(kid.status != "dead" for kid in root.children)
        return SearchResult(root, nodes, best, self.simulations, rollout_frames, reached_goal=safe)

    def move(self, result: SearchResult) -> int:
        """The move to play: the root's most-visited child that isn't dead."""
        children = result.root.children
        alive = [kid for kid in children if kid.status != "dead"] or children
        if not alive and self.net is not None and result.root.prior is not None:
            # No search (simulations=0): the network alone picks.
            return self.actions[int(np.argmax(result.root.prior))]
        if not alive:
            return RUN
        return max(alive, key=lambda kid: (kid.visits, kid.q(self.backup))).action
