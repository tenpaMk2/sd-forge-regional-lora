"""Forge Couple Basic mode layout, reproduced with the same arithmetic as
lib_couple/mapping.py `basic_mapping` + scripts/forge_couple.py (pure python).

Basic splits the image into equal tiles:
- line count = tile count + (1 if a background line is used, else 0)
- tile size in pixels along the split axis: ((axis - 1) // tile_count) + 1
- direction "Horizontal" splits the width (tiles are columns side by side);
  anything else splits the height (tiles are rows stacked vertically)
- tile weight is 1.25 when background is "None", otherwise 1.0
- a background line ("First Line" / "Last Line") is not a region: its entry
  covers the whole image with background_weight (clamped to at least 0.1,
  as Forge Couple does)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BasicEntry:
    line_index: int            # position in the prompt lines / Forge Couple entries
    tile_index: int | None     # None for the background line
    rect_px: tuple             # (x_from, x_to, y_from, y_to) in pixels, clipped
    weight: float

    @property
    def is_background(self) -> bool:
        return self.tile_index is None

    def rect_normalized(self, width: int, height: int) -> list:
        x1, x2, y1, y2 = self.rect_px
        return [x1 / width, x2 / width, y1 / height, y2 / height, self.weight]


@dataclass
class BasicLayout:
    entries: list[BasicEntry]  # one per prompt line, in line order
    background: str
    is_horizontal: bool

    @property
    def tile_count(self) -> int:
        return sum(1 for e in self.entries if not e.is_background)

    @property
    def tiles(self) -> list[BasicEntry]:
        return [e for e in self.entries if not e.is_background]

    @property
    def background_entry(self) -> BasicEntry | None:
        for e in self.entries:
            if e.is_background:
                return e
        return None


def min_line_count(background: str) -> int:
    """Forge Couple itself is invalid below this many lines."""
    return 2 if background == "None" else 3


def basic_layout(line_count: int, width: int, height: int, is_horizontal: bool,
                 background: str, background_weight: float) -> BasicLayout | None:
    """Returns None when Forge Couple itself would be invalid (too few lines)."""
    if line_count < min_line_count(background):
        return None
    no_background = background == "None"
    tile_count = line_count - (0 if no_background else 1)
    tile_weight = 1.25 if no_background else 1.0
    bg_weight = 0.0 if no_background else max(0.1, float(background_weight))
    axis = width if is_horizontal else height
    tile_size = (axis - 1) // tile_count + 1

    entries: list[BasicEntry] = []
    for line in range(line_count):
        if background == "First Line" and line == 0:
            entries.append(BasicEntry(line, None, (0, width, 0, height), bg_weight))
            continue
        if background == "Last Line" and line == line_count - 1:
            entries.append(BasicEntry(line, None, (0, width, 0, height), bg_weight))
            continue
        tile = line - 1 if background == "First Line" else line
        start = tile * tile_size
        end = min((tile + 1) * tile_size, axis)
        if is_horizontal:
            rect = (start, end, 0, height)
        else:
            rect = (0, width, start, end)
        entries.append(BasicEntry(line, tile, rect, tile_weight))
    return BasicLayout(entries, background, is_horizontal)
