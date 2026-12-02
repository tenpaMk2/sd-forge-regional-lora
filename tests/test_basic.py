"""Unit tests for the Forge Couple Basic layout reproduction (pure python).

The expected values follow lib_couple/mapping.py `basic_mapping` and
scripts/forge_couple.py of Forge Couple c7884e8:
tile_size = ((axis - 1) // tile_count) + 1, tile weight 1.25 with
background "None" and 1.0 otherwise, background weight clamped to >= 0.1.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib_regional_lora.basic import basic_layout, min_line_count


class BasicLayoutTest(unittest.TestCase):
    def test_no_background_vertical_split(self):
        # direction is not "Horizontal" -> tiles are rows along the height.
        layout = basic_layout(2, 1152, 896, False, "None", 0.5)
        self.assertEqual(layout.tile_count, 2)
        # tile_size = (896 - 1) // 2 + 1 = 448
        self.assertEqual(layout.tiles[0].rect_px, (0, 1152, 0, 448))
        self.assertEqual(layout.tiles[1].rect_px, (0, 1152, 448, 896))
        self.assertTrue(all(e.weight == 1.25 for e in layout.tiles))
        self.assertIsNone(layout.background_entry)

    def test_no_background_horizontal_split(self):
        layout = basic_layout(2, 1152, 896, True, "None", 0.5)
        # tile_size = (1152 - 1) // 2 + 1 = 576
        self.assertEqual(layout.tiles[0].rect_px, (0, 576, 0, 896))
        self.assertEqual(layout.tiles[1].rect_px, (576, 1152, 0, 896))

    def test_uneven_split_clips_last_tile(self):
        layout = basic_layout(3, 1000, 900, True, "None", 0.5)
        # tile_size = (1000 - 1) // 3 + 1 = 334; last tile ends at 1002 -> clipped
        self.assertEqual(layout.tiles[2].rect_px, (668, 1000, 0, 900))

    def test_first_line_background_is_common_full_entry(self):
        layout = basic_layout(3, 1152, 896, True, "First Line", 0.5)
        self.assertEqual(layout.tile_count, 2)
        bg = layout.background_entry
        self.assertEqual(bg.line_index, 0)
        self.assertEqual(bg.rect_px, (0, 1152, 0, 896))
        self.assertEqual(bg.weight, 0.5)
        # tiles follow the background line, in order, weight 1.0
        self.assertEqual([e.line_index for e in layout.tiles], [1, 2])
        self.assertEqual([e.tile_index for e in layout.tiles], [0, 1])
        self.assertTrue(all(e.weight == 1.0 for e in layout.tiles))
        self.assertEqual(layout.tiles[0].rect_px, (0, 576, 0, 896))

    def test_last_line_background(self):
        layout = basic_layout(3, 1152, 896, False, "Last Line", 0.05)
        bg = layout.background_entry
        self.assertEqual(bg.line_index, 2)
        # background weight is clamped to at least 0.1, as Forge Couple does
        self.assertEqual(bg.weight, 0.1)
        self.assertEqual([e.tile_index for e in layout.tiles], [0, 1])

    def test_too_few_lines_is_invalid_like_forge_couple(self):
        self.assertEqual(min_line_count("None"), 2)
        self.assertEqual(min_line_count("First Line"), 3)
        self.assertIsNone(basic_layout(1, 512, 512, True, "None", 0.5))
        self.assertIsNone(basic_layout(2, 512, 512, True, "First Line", 0.5))
        self.assertIsNotNone(basic_layout(2, 512, 512, True, "None", 0.5))

    def test_normalized_rect_matches_advanced_mapping_shape(self):
        layout = basic_layout(2, 1152, 896, True, "None", 0.5)
        self.assertEqual(
            layout.tiles[0].rect_normalized(1152, 896), [0.0, 0.5, 0.0, 1.0, 1.25]
        )


if __name__ == "__main__":
    unittest.main()
