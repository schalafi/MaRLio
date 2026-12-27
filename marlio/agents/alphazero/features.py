"""What the network sees: the moment of the game, as 688 numbers.

The network never looks at the screen. Like MarI/O, it reads the game's
RAM, which is smaller and already means something:

1. **The last 4 MarI/O grids** (``marlio/inputs.py``): 13x13 blocks around
   Mario, solid = 1, enemy = -1, empty = 0. One grid is a photo; four
   grids, one per move, are a short clip, so the network can tell which
   way a Goomba walks or whether Mario is going up or down.
   4 x 169 = 676 numbers.
2. **12 numbers the grid can't show**, each scaled to about -1..1:

   ==================  =====================================================
   ``x_speed``         Mario's speed left (-) or right (+); 1 = top running speed
   ``y_speed``         falling (+) or rising (-)
   ``on_ground``       1 when standing on something, so he can jump
   ``a_held``          1 while A is held: Mario only jumps on a *new* press
   ``b_held``          1 while B (run) is held
   ``small``           1 when small Mario
   ``big``             1 when big Mario
   ``fire``            1 when fire Mario
   ``x_in_block``      where Mario is inside his 16-px block, left to right (0..1)
   ``y_in_block``      the same, top to bottom: the grid is coarse, but
                       whether a jump clears a pipe is a matter of pixels
   ``screen_x``        how far across the screen Mario is (0..1); enemies
                       only appear once the screen scrolls to them
   ``facing_left``     1 when Mario faces left
   ==================  =====================================================

Every node of the MCTS tree keeps its own last-4 grids (``History``), so a
moment of the search gets the clip of the moves that led to it.

The RAM addresses come from the Super Mario Bros. disassembly; the grid
built from stable-retro's RAM (which the search uses) is the same as the one
built from nes-py's at the same moment (checked in ``tests/test_alphazero.py``).
"""

from __future__ import annotations

import numpy as np

from marlio.inputs import GRID_SIZE, TILE_SIZE, input_grid

FRAMES_STACKED = 4
GRID_CELLS = GRID_SIZE * GRID_SIZE
NUMBER_NAMES = ("x_speed", "y_speed", "on_ground", "a_held", "b_held", "small", "big", "fire",
                "x_in_block", "y_in_block", "screen_x", "facing_left")
SIZE = FRAMES_STACKED * GRID_CELLS + len(NUMBER_NAMES)

# RAM addresses (SMB disassembly names in brackets).
_X_SPEED = 0x57          # [Player_X_Speed], signed; 48 at top running speed
_Y_SPEED = 0x9F          # [Player_Y_Speed], signed; about -6..+5 in a jump
_FLOAT_STATE = 0x1D      # [Player_State]: 0 on the ground, 1 jumping, 2 falling
_BUTTONS = 0x0A          # [A_B_Buttons]: bit 7 A held, bit 6 B held
_FACING = 0x33           # [PlayerFacingDir]: 1 right, 2 left
_POWER = 0x756           # [PlayerStatus]: 0 small, 1 big, 2 fire
_PAGE, _X, _Y = 0x6D, 0x86, 0xCE
_SCREEN_LEFT_PAGE, _SCREEN_LEFT_X = 0x71A, 0x71C
TOP_X_SPEED, TOP_Y_SPEED = 48.0, 8.0

History = tuple[np.ndarray, ...]


def _signed(byte: int) -> int:
    return byte - 256 if byte >= 128 else byte


def numbers(ram: np.ndarray) -> np.ndarray:
    """The 12 numbers about Mario the grid can't show (order: ``NUMBER_NAMES``)."""
    x = int(ram[_PAGE]) * 256 + int(ram[_X])
    screen_left = int(ram[_SCREEN_LEFT_PAGE]) * 256 + int(ram[_SCREEN_LEFT_X])
    power = int(ram[_POWER])
    buttons = int(ram[_BUTTONS])
    return np.array([
        _signed(int(ram[_X_SPEED])) / TOP_X_SPEED,
        _signed(int(ram[_Y_SPEED])) / TOP_Y_SPEED,
        float(ram[_FLOAT_STATE] == 0),
        float(buttons & 0x80 != 0),
        float(buttons & 0x40 != 0),
        float(power == 0),
        float(power == 1),
        float(power >= 2),
        (x % TILE_SIZE) / TILE_SIZE,
        (int(ram[_Y]) % TILE_SIZE) / TILE_SIZE,
        min(max(x - screen_left, 0), 255) / 255,
        float(ram[_FACING] == 2),
    ], dtype=np.float32)


def push(history: History | None, ram: np.ndarray) -> History:
    """The last-4 grids after one more move: drop the oldest, add this moment's.

    With no history yet (the start of a level), the first grid is repeated,
    as if Mario had been standing still.
    """
    grid = input_grid(ram).reshape(-1)
    if history is None:
        return (grid,) * FRAMES_STACKED
    return history[1:] + (grid,)


def encode(history: History, ram: np.ndarray) -> np.ndarray:
    """The network's input for this moment: 4 grids (oldest first) + 12 numbers."""
    return np.concatenate([*(grid.astype(np.float32) for grid in history), numbers(ram)])


def describe(x: np.ndarray) -> str:
    """The input as text, for looking at what the network sees."""
    from marlio.inputs import grid_to_text

    grid = x[(FRAMES_STACKED - 1) * GRID_CELLS:FRAMES_STACKED * GRID_CELLS].reshape(GRID_SIZE, GRID_SIZE)
    text = grid_to_text(grid.astype(np.int8))
    values = x[FRAMES_STACKED * GRID_CELLS:]
    return text + "\n" + "  ".join(f"{name} {value:+.2f}" for name, value in zip(NUMBER_NAMES, values))
