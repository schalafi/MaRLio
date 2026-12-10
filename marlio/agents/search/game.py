"""A Super Mario Bros. game that can be saved and loaded at any moment.

Search algorithms (A*, MCTS, Go-Explore) all do the same thing over and over:

    remember this moment of the game -> try some buttons -> see what happens
    -> go back to the remembered moment -> try other buttons

That needs an emulator with *savestates*: a snapshot of the whole console
(CPU, RAM, picture and sound chips) that can be loaded again and again.
nes-py, the emulator behind gym-super-mario-bros, keeps only one snapshot
at a time, which isn't enough for a search tree with thousands of moments.
stable-retro's NES emulator (FCEUmm) has as many as we like (each about
13 KB), runs about 5 times faster, and emulates the sound chip, so the same
emulator also gives the videos their music.

``Game`` wraps that emulator for Mario:

* ``Game(world, stage)`` boots the ROM and starts the chosen level, the way
  gym-super-mario-bros does (the ROM comes from that package).
* ``save()`` / ``load(state)`` take and restore a snapshot.
* ``step(byte, frames)`` holds the controller ``byte`` for some frames and
  returns where Mario went (``MarioInfo`` per frame), so a search can see
  the path Mario takes, not only where he ends up.
* ``screen()`` and ``audio()`` give the picture and the sound of the last frame.

Everything about Mario is read from the RAM, at the same addresses
gym-super-mario-bros uses, so ``x``, ``dead`` and ``cleared`` mean the same
here as in the NEAT runs.

Needs stable-retro: ``uv sync --extra sound``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The controller byte (as marlio.controller and nes-py encode it) to
# stable-retro's button order: B, (none), SELECT, START, UP, DOWN, LEFT, RIGHT, A.
_RETRO_BUTTON_BITS = (0b10, 0, 0b100, 0b1000, 0b10000, 0b100000, 0b1000000, 0b10000000, 0b1)
_MASKS = [np.array([(byte & bit) != 0 for bit in _RETRO_BUTTON_BITS], np.uint8) for byte in range(256)]
START = 0b1000
SCREEN_CROP = 8

# RAM addresses (see gym_super_mario_bros/smb_env.py and the SMB disassembly).
_PAGE, _X, _Y_PIXEL, _Y_VIEWPORT = 0x6D, 0x86, 0xCE, 0xB5
_SCREEN_LEFT_PAGE, _SCREEN_LEFT_X = 0x71A, 0x71C
_PLAYER_STATE = 0x0E        # 0x06 dead, 0x0B dying, 0x08 normal
# Going into a pipe: Mario walks or sinks into it, then the game moves him to
# another area (1-2's exit pipe leads outside, to the flag). His x stops
# meaning progress until he comes out, so the search counts the way in as a goal.
_INTO_PIPE_SIDEWAYS, _INTO_PIPE_DOWN = 0x02, 0x03
# Standing on the ground, Mario's top is at y 176 (small) or 160 (big); his
# top below this line means he's inside a pit. The game only notices once
# he has fallen off the screen, 10-15 frames later, but by then nothing
# can save him, so the search should know straight away.
_PIT_Y = 200
_GAME_MODE = 0x770          # 1 playing, 2 world over
_FLOAT_STATE = 0x1D         # 3 = sliding down the flagpole
_ENEMY_TYPES = slice(0x16, 0x1B)
_FLAGPOLE, _BOWSER = 0x31, 0x2D
_TIME_DIGITS = 0x7F8
_PRELEVEL_TIMER = 0x7A0
_WORLD, _STAGE, _AREA = 0x75F, 0x75C, 0x760
_LIVES = 0x75A
_POWER = 0x756              # 0 small, 1 big, 2 fire


def area_for(world: int, stage: int) -> int:
    """The area number the ROM loads for a world and stage (as gym-super-mario-bros does).

    In worlds 1, 2, 4 and 7 stage 2 starts with a short outdoor area (the
    walk into the pipe), so every later stage's area is one more.
    """
    return stage + 1 if world in {1, 2, 4, 7} and stage >= 2 else stage


@dataclass(frozen=True)
class MarioInfo:
    """Where Mario is and how he's doing, read from the RAM after a frame."""

    x: int            # in the level, in pixels (gym-super-mario-bros's x_pos)
    y: int            # on the screen, in pixels from the top (top of Mario's sprite)
    screen_left: int  # the level x shown at the left edge of the screen
    power: int        # 0 small, 1 big, 2 fire
    dead: bool        # dying, dead, or falling into a pit (doomed)
    cleared: bool     # reached the flag (or Bowser's axe)
    piping: bool = False  # going into a pipe (sideways or down): the level continues elsewhere

    @property
    def screen_x(self) -> int:
        return self.x - self.screen_left


class Game:
    """One Super Mario Bros. emulator, started at a chosen level, with savestates.

    stable-retro allows one emulator per process; make one ``Game`` per
    process (and use processes, not threads, to search in parallel).
    """

    def __init__(self, world: int = 1, stage: int = 1):
        try:
            from stable_retro import _retro
        except ImportError as error:
            raise ImportError("search needs stable-retro: install it with `uv sync --extra sound`") from error
        from gym_super_mario_bros._roms import smb1_rom_path

        self.world, self.stage = world, stage
        self.emulator = _retro.RetroEmulator(smb1_rom_path())
        self._data = _retro.GameDataGlue()
        self.emulator.configure_data(self._data)
        self.audio_rate = self.emulator.get_audio_rate()
        self._boot()
        self.start = self.save()

    # -- RAM ------------------------------------------------------------
    @property
    def ram(self) -> np.ndarray:
        """The NES's 2 KB of RAM (a copy, read after the last frame)."""
        self._data.update_ram()
        blocks = self._data.memory.blocks
        return np.frombuffer(blocks[0] + blocks[1024], np.uint8)

    def _poke(self, address: int, value: int) -> None:
        self._data.memory.assign(address, "|u1", value)

    def info(self, ram: np.ndarray | None = None) -> MarioInfo:
        ram = self.ram if ram is None else ram
        x = int(ram[_PAGE]) * 256 + int(ram[_X])
        screen_left = int(ram[_SCREEN_LEFT_PAGE]) * 256 + int(ram[_SCREEN_LEFT_X])
        stage_over = bool(np.isin(ram[_ENEMY_TYPES], (_FLAGPOLE, _BOWSER)).any()) and ram[_FLOAT_STATE] == 3
        return MarioInfo(
            x=x,
            y=int(ram[_Y_PIXEL]) if ram[_Y_VIEWPORT] == 1 else (240 if ram[_Y_VIEWPORT] > 1 else 0),
            screen_left=screen_left,
            power=int(ram[_POWER]),
            dead=bool(ram[_PLAYER_STATE] in (0x06, 0x0B) or ram[_Y_VIEWPORT] > 1
                      or (ram[_Y_VIEWPORT] == 1 and ram[_Y_PIXEL] > _PIT_Y and ram[_PLAYER_STATE] == 0x08)),
            cleared=bool(stage_over or ram[_GAME_MODE] == 2),
            piping=bool(ram[_PLAYER_STATE] in (_INTO_PIPE_SIDEWAYS, _INTO_PIPE_DOWN)),
        )

    # -- playing ----------------------------------------------------------
    def frame(self, byte: int) -> None:
        """Play one frame holding the controller ``byte``."""
        self.emulator.set_button_mask(_MASKS[byte], 0)
        self.emulator.step()

    def step(self, byte: int, frames: int = 1) -> list[MarioInfo]:
        """Hold ``byte`` for ``frames`` frames; Mario's info after each one."""
        out = []
        for _ in range(frames):
            self.frame(byte)
            out.append(self.info())
        return out

    def save(self) -> bytes:
        return self.emulator.get_state()

    def load(self, state: bytes) -> None:
        self.emulator.set_state(state)

    def screen(self) -> np.ndarray:
        """The last frame's picture, 224 x 240 x 3 RGB.

        stable-retro crops the 8-pixel border the NES draws all round
        (TVs hid it), so screen pixel (x, y) is ``SCREEN_CROP`` less than
        the game's own coordinates.
        """
        return self.emulator.get_screen()

    def close(self) -> None:
        """Free the emulator, so this process can make another one."""
        self.emulator = None
        self._data = None

    def audio(self) -> np.ndarray:
        """The last frame's sound: int16 stereo samples at ``audio_rate``."""
        return self.emulator.get_audio()

    # -- starting a level -------------------------------------------------
    def _time_left(self) -> int:
        digits = self.ram[_TIME_DIGITS:_TIME_DIGITS + 3]
        if (digits > 9).any():  # the RAM isn't set up yet, just after power-on
            return 0
        return int(digits[0]) * 100 + int(digits[1]) * 10 + int(digits[2])

    def _boot(self) -> None:
        """Press start until the chosen level is being played (like gym-super-mario-bros)."""
        self.frame(START)
        self.frame(0)
        while self._time_left() == 0:
            self.frame(START)
            self._poke(_WORLD, self.world - 1)
            self._poke(_STAGE, self.stage - 1)
            self._poke(_AREA, area_for(self.world, self.stage) - 1)
            self.frame(0)
            self._poke(_PRELEVEL_TIMER, 0)
        # Then idle until the clock starts ticking, so Mario can move.
        last = self._time_left()
        while self._time_left() >= last:
            last = self._time_left()
            self.frame(START)
            self.frame(0)
