"""The button combos a search tries at every step.

A search tree grows by "branching factor ^ depth", so the menu is kept
short: only combos a Mario player actually uses. Every combo is held for a
few frames (``FRAMES_PER_ACTION``); 4 frames is 1/15 of a second, short
enough to land precise jumps, long enough to look several seconds ahead.

Holding A longer makes Mario jump higher, and Mario only jumps on a *new*
press of A, so "A held" followed by "A held" is one long jump, while "A
held", "no A", "A held" is two jumps. The search finds out which it needs by
trying, because it plays the real game.
"""

from marlio.controller import BUTTON_BITS

FRAMES_PER_ACTION = 4

_R, _L = BUTTON_BITS["right"], BUTTON_BITS["left"]
_A, _B = BUTTON_BITS["A"], BUTTON_BITS["B"]

# (name, controller byte). B is "run" (and fireballs when Mario has a flower).
# Walking (right without B) is left out: running is as precise at this
# step size, and every combo in the menu multiplies the tree's width.
ACTIONS: tuple[tuple[str, int], ...] = (
    ("run right", _R | _B),
    ("run right + jump", _R | _B | _A),
    ("jump", _A),
    ("nothing", 0),
    ("run left", _L | _B),
    ("run left + jump", _L | _B | _A),
)

ACTION_NAMES = {byte: name for name, byte in ACTIONS}
