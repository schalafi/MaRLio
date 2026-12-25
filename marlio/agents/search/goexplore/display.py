"""Showing Go-Explore: the archive drawn as a map of the level that fills in as it explores.

A frame (1280 x 736) has four parts:

* **top**, the whole level, small. It starts black: a part of the level
  appears only once some exploration has seen it on screen. Every cell in
  the archive is a dot; the white box is the part shown large below.
* **left**, the game, where the current exploration is.
* **right**, the archive around the chosen cell, large: one square per
  cell (16 x 16 pixels of the level), brighter the more often it was
  chosen to explore from; the chosen cell is outlined in white, the
  current exploration is the yellow line, new cells flash green.
* **bottom**, the numbers, and how the archive grew (cells and the
  furthest x, per iteration).

Only the level's first area is drawn; cells in other areas (bonus rooms
under pipes) are counted in the text.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from marlio.agents.search.display import BACKGROUND, DIM, TEXT, _font
from marlio.agents.search.game import SCREEN_CROP, MarioInfo

WIDTH, HEIGHT = 1280, 736
NEW = (40, 230, 100)
CHOSEN = (255, 255, 255)
PATH, PATH_DIED = (255, 214, 0), (235, 55, 45)
FLAG = (255, 214, 0)
CELLS_LINE, X_LINE = (90, 140, 255), (255, 150, 60)

# The score line (MARIO, coins, WORLD, TIME) at the top of the screen isn't part of the level.
HUD_ROWS = 28

# About how long each level is (the flag's x, plus the castle), for the overview's scale.
LEVEL_LENGTH = {(1, 1): 3400, (1, 2): 3600, (1, 3): 2800, (1, 4): 2600}


def _heat(fraction: np.ndarray) -> np.ndarray:
    """0..1 -> RGB, dark purple to orange to pale yellow (like matplotlib's inferno)."""
    from matplotlib import colormaps

    return (colormaps["inferno"](0.25 + 0.75 * np.clip(fraction, 0, 1))[..., :3] * 255).astype(np.uint8)


class LevelPicture:
    """The level's picture, column by column, as explorations reveal it."""

    def __init__(self, length: int):
        self.pixels = np.zeros((224, length + 512, 3), np.uint8)
        self.revealed = np.zeros(length + 512, bool)
        self.low, self.high = 1 << 30, -1            # the revealed range of level x (contiguous enough)

    def reveal(self, screen: np.ndarray, screen_left: int) -> None:
        left = screen_left + SCREEN_CROP
        right = min(left + screen.shape[1], len(self.revealed))
        if left >= self.low and right - 1 <= self.high:
            return
        new = ~self.revealed[left:right]
        part = screen[:, :right - left].copy()
        part[:HUD_ROWS] = part[HUD_ROWS]          # paint the score line over with the sky below it
        self.pixels[:, left:right][:, new] = part[:, new]
        self.revealed[left:right] = True
        self.low, self.high = min(self.low, left), max(self.high, right - 1)

    def needs(self, screen_left: int) -> bool:
        left = screen_left + SCREEN_CROP
        return left < self.low or left + 223 > self.high


class ExploreDisplay:
    """Draws one Go-Explore frame from the explorer's archive and the current iteration."""

    def __init__(self, explorer, title: str = "Go-Explore"):
        self.ge = explorer
        game = explorer.game
        self.title = f"{title} on World {game.world}-{game.stage}"
        self.length = LEVEL_LENGTH.get((game.world, game.stage), 3600)
        self.picture = LevelPicture(self.length)
        self.area = explorer.start.area
        self.size = explorer.cell_size
        self.font, self.small, self.big = _font(18), _font(15), _font(26)
        self.overview_scale = (WIDTH - 16) / self.length
        self.overview_height = int(224 * self.overview_scale)
        self.game_box = (8, 48 + self.overview_height + 10, 480, 448)       # x, y, w, h
        gx, gy, gw, gh = self.game_box
        self.zoom_box = (gx + gw + 8, gy, WIDTH - (gx + gw + 8) - 8, gh)
        self.zoom = 2
        self.zoom_center = explorer.start.info.x

    # -- feeding it -----------------------------------------------------------
    def see(self, game, info: MarioInfo) -> None:
        """Call with every frame you have (cheap unless it reveals new level)."""
        if self.picture.needs(info.screen_left):
            from marlio.agents.search.game import _AREA

            if int(game.ram[_AREA]) == self.area:
                self.picture.reveal(game.screen(), info.screen_left)

    # -- drawing --------------------------------------------------------------
    def draw(self, screen: np.ndarray, it=None, step: str = "", banner: str | None = None,
             lines: Sequence[str] = (), follow_x: int | None = None, path_override=None) -> np.ndarray:
        frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.text((10, 10), self.title, font=self.big, fill=TEXT)
        if step:
            draw.text((WIDTH - 10, 12), step, font=self.big, fill=PATH, anchor="ra")
        cells = [cell for cell in self.ge.archive.values() if cell.area == self.area]
        top = max((cell.chosen for cell in cells), default=1)
        path = path_override if path_override is not None else (it.path if it is not None else [])
        self._overview(frame, draw, cells, top, path)
        # the game
        gx, gy, gw, gh = self.game_box
        frame.paste(Image.fromarray(screen).resize((gw, gh), Image.Resampling.NEAREST), (gx, gy))
        if banner:
            width = draw.textlength(banner, font=self.big)
            draw.rectangle([gx + gw / 2 - width / 2 - 10, gy + 70, gx + gw / 2 + width / 2 + 10, gy + 108],
                           fill=(0, 0, 0, 200))
            draw.text((gx + gw / 2, gy + 89), banner, font=self.big, fill=TEXT, anchor="mm")
        # the zoomed archive
        if follow_x is not None:
            target = follow_x
        elif it is not None:
            target = it.path[-1].x if it.path else it.start.info.x
        else:
            target = self.zoom_center
        # glide towards the target, so the zoom doesn't jump about
        self.zoom_center += (target - self.zoom_center) * 0.25
        self._zoomed(frame, cells, top, it, path_override)
        # text and the growth chart
        y = gy + gh + 10
        cleared = self.ge.best_cleared
        other = len(self.ge.archive) - len(cells)
        text = [f"iteration {self.ge.iterations:,}   cells {len(self.ge.archive):,}"
                + (f" ({other} in bonus rooms)" if other else ""),
                f"furthest x {self.ge.best_x:,}"
                + (f"   flag reached in {cleared.frames / 60:.1f} s of game" if cleared else ""),
                *lines]
        for i, line in enumerate(text):
            draw.text((10, y + 4 + 22 * i), line, font=self.font, fill=TEXT if i < 2 else DIM)
        self._chart(draw, (620, y, WIDTH - 10, HEIGHT - 8))
        return np.asarray(frame)

    def _overview(self, frame: Image.Image, draw: ImageDraw.ImageDraw, cells, top: int, path) -> None:
        s = self.overview_scale
        level = self.picture.pixels[:, :self.length]
        small = Image.fromarray((level * 0.55).astype(np.uint8)).resize((WIDTH - 16, self.overview_height),
                                                                        Image.Resampling.BILINEAR)
        frame.paste(small, (8, 44))
        if cells:
            fraction = np.log1p([cell.chosen for cell in cells]) / np.log1p(max(top, 1))
            colours = _heat(np.asarray(fraction))
            for cell, colour in zip(cells, colours):
                x = 8 + (cell.key[1] * self.size + 8) * s
                y = 44 + (cell.key[2] * self.size + 8 - SCREEN_CROP) * s
                draw.rectangle([x, y, x + max(2, self.size * s) - 1, y + max(2, self.size * s) - 1],
                               fill=(*(int(c) for c in colour), 150))
        zw = self.zoom_box[2] / self.zoom
        left = max(0.0, self.zoom_center - zw / 2)
        if path:
            points = [(8 + (info.x + 8) * s, 44 + (info.y + 8 - SCREEN_CROP) * s) for info in path
                      if info.y < 224 and not info.piping]
            if len(points) > 1:
                draw.line(points, fill=(*PATH, 255), width=2)
        draw.rectangle([8 + left * s, 44, 8 + (left + zw) * s, 44 + self.overview_height], outline=CHOSEN, width=2)

    def _zoomed(self, frame: Image.Image, cells, top: int, it, path_override) -> None:
        zx, zy, zwidth, zheight = self.zoom_box
        z = self.zoom
        width = int(zwidth / z)
        left = max(0, round(self.zoom_center - width / 2))
        lo, hi = max(left, 0), left + width
        crop = np.zeros((224, width, 3), np.uint8)
        src = self.picture.pixels[:, lo:min(hi, self.picture.pixels.shape[1])]
        crop[:, lo - left:lo - left + src.shape[1]] = src
        image = Image.fromarray((crop * 0.6).astype(np.uint8)).resize((width * z, 224 * z), Image.Resampling.NEAREST)
        image = image.crop((0, 0, zwidth, zheight)).convert("RGBA")
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        size = self.size * z
        new = {cell.key for cell in it.new} if it is not None else set()
        visible = [cell for cell in cells if -size <= (cell.key[1] * self.size + 8 - left) * z <= zwidth]
        heat = _heat(np.log1p([cell.chosen for cell in visible]) / np.log1p(max(top, 1)))
        for cell, rgb in zip(visible, heat):
            x = (cell.key[1] * self.size + 8 - left) * z
            y = (cell.key[2] * self.size + 8 - SCREEN_CROP) * z
            colour = (*NEW, 220) if cell.key in new else (*(int(c) for c in rgb), 125)
            draw.rectangle([x + 1, y + 1, x + size - 2, y + size - 2], fill=colour)
            if cell.cleared:
                draw.rectangle([x, y, x + size - 1, y + size - 1], outline=FLAG, width=3)
        path = path_override if path_override is not None else (it.path if it is not None else [])
        points = [((info.x + 8 - left) * z, (info.y + 8 - SCREEN_CROP) * z) for info in path
                  if info.y < 224 and not info.piping]
        if it is not None and path_override is None:
            c = it.start
            x = (c.key[1] * self.size + 8 - left) * z
            y = (c.key[2] * self.size + 8 - SCREEN_CROP) * z
            draw.rectangle([x - 2, y - 2, x + size + 1, y + size + 1], outline=CHOSEN, width=3)
            points.insert(0, ((c.info.x + 8 - left) * z, (c.info.y + 8 - SCREEN_CROP) * z))
        if len(points) > 1:
            colour = PATH_DIED if it is not None and it.died and path_override is None else PATH
            draw.line(points, fill=(*colour, 255), width=3)
        image = Image.alpha_composite(image, layer).convert("RGB")
        frame.paste(image, (zx, zy))
        d = ImageDraw.Draw(frame)
        d.text((zx + 8, zy + 6), "the archive: one square per cell, brighter = chosen more often",
               font=self.small, fill=TEXT)

    def _chart(self, draw: ImageDraw.ImageDraw, box) -> None:
        x0, y0, x1, y1 = box
        history = self.ge.history
        draw.text((x0, y0), "cells in the archive", font=self.small, fill=CELLS_LINE)
        draw.text((x1, y0), "furthest x", font=self.small, fill=X_LINE, anchor="ra")
        top_y, bottom = y0 + 22, y1 - 4
        draw.rectangle([x0, top_y, x1, bottom], outline=(45, 45, 55))
        if len(history) < 2:
            return
        n = history[-1][0]
        cells_top = max(h[1] for h in history)
        step = max(1, len(history) // 600)
        sample = history[::step] + [history[-1]]
        for index, top, colour in ((1, cells_top, CELLS_LINE), (2, self.length, X_LINE)):
            points = [(x0 + h[0] / n * (x1 - x0), bottom - h[index] / max(top, 1) * (bottom - top_y))
                      for h in sample]
            draw.line(points, fill=colour, width=2)

    # -- the summary picture --------------------------------------------------
    def map_image(self, actions_path: Sequence[MarioInfo] = ()) -> Image.Image:
        """The whole level at 2x with every cell of the archive, and the run to the flag in yellow."""
        z = 2
        high = max(self.picture.high + 1, 256)
        level = self.picture.pixels[:, :high]
        image = Image.fromarray((level * 0.5).astype(np.uint8)).resize((high * z, 224 * z), Image.Resampling.NEAREST)
        image = image.convert("RGBA")
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        cells = [cell for cell in self.ge.archive.values() if cell.area == self.area]
        top = max((cell.chosen for cell in cells), default=1)
        size = self.size * z
        heat = _heat(np.log1p([cell.chosen for cell in cells]) / np.log1p(max(top, 1)))
        for cell, rgb in zip(cells, heat):
            x = (cell.key[1] * self.size + 8) * z
            y = (cell.key[2] * self.size + 8 - SCREEN_CROP) * z
            draw.rectangle([x + 1, y + 1, x + size - 2, y + size - 2], fill=(*(int(c) for c in rgb), 140))
        points = [((info.x + 8) * z, (info.y + 8 - SCREEN_CROP) * z) for info in actions_path
                  if info.y < 224 and not info.piping]
        if len(points) > 1:
            draw.line(points, fill=(*PATH, 255), width=3)
        image = Image.alpha_composite(image, layer).convert("RGB")
        out = Image.new("RGB", (image.width, image.height + 60), BACKGROUND)
        out.paste(image, (0, 60))
        d = ImageDraw.Draw(out)
        d.text((12, 8), f"{self.title}: the archive after {self.ge.iterations:,} iterations "
               f"({len(self.ge.archive):,} cells)", font=self.big, fill=TEXT)
        d.text((12, 38), "one square per cell (16 x 16 px), brighter = chosen more often to explore from; "
               "yellow = the run to the flag", font=self.small, fill=DIM)
        return out
