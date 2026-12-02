"""Unit tests for the assignment rules (pure python, no Forge / torch needed).

Run from the repository root:  python -m unittest discover -s tests

The assignment unit is a tag: (LoRA key, weight). A tag applies to the
regions whose lines it is written on; a tag written on every line is common.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib_regional_lora.assign import LoraInfo, build_plan, per_line_assign

A = "/loras/a.safetensors"
B = "/loras/b.safetensors"
STYLE = "/loras/style.safetensors"


def loras(*names):
    return [LoraInfo(key=f"/loras/{n}.safetensors", names=[n]) for n in names]


def short(k):
    return k.rsplit("/", 1)[-1].removesuffix(".safetensors")


class PerLineTest(unittest.TestCase):
    def test_tag_applies_only_to_its_own_line(self):
        plan = per_line_assign(
            ["left girl <lora:a:0.8>", "right girl <lora:b:0.8>"],
            loras("a", "b", "style"),
        )
        self.assertEqual(plan.region_sets[0], frozenset({(A, 0.8)}))
        self.assertEqual(plan.region_sets[1], frozenset({(B, 0.8)}))
        # style is written nowhere: it has no tag, so the plan does not
        # manage it (Forge keeps it applied everywhere, as before).
        self.assertEqual(plan.common, set())
        self.assertEqual(plan.source, "per_line")
        self.assertTrue(plan.useful)

    def test_same_tag_on_every_line_is_common(self):
        plan = per_line_assign(
            ["left <lora:a:1> <lora:style:1>", "right <lora:b:1> <lora:style:1>"],
            loras("a", "b", "style"),
        )
        self.assertEqual(plan.common, {(STYLE, 1.0)})
        self.assertNotIn(STYLE, plan.regional_keys)

    def test_same_lora_different_weights_are_different_tags(self):
        plan = per_line_assign(
            ["left <lora:style:0.5>", "right <lora:style:1.0>"],
            loras("style"),
        )
        self.assertEqual(plan.region_sets[0], frozenset({(STYLE, 0.5)}))
        self.assertEqual(plan.region_sets[1], frozenset({(STYLE, 1.0)}))
        self.assertEqual(plan.common, set())
        # the record tells the two tags apart
        self.assertIn("style@0.5", plan.describe(short))
        self.assertIn("style@1", plan.describe(short))

    def test_tags_only_on_last_line_are_last_regions_tags(self):
        # No special-casing of the aggregated form: tags sitting on the last
        # line are the last region's tags, by the one simple rule.
        plan = per_line_assign(
            ["left girl", "right girl <lora:a:0.8> <lora:b:0.8> <lora:style:1>"],
            loras("a", "b", "style"),
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.region_sets[0], frozenset())
        self.assertEqual(
            plan.region_sets[1],
            frozenset({(A, 0.8), (B, 0.8), (STYLE, 1.0)}),
        )

    def test_common_only_tag_is_duplicated_and_actionable(self):
        # The reported bug: no character LoRAs, only the style LoRA written
        # on every line at 0.8. Nothing to separate (useful is False), but
        # the tag is registered once per line, so the plan must still be
        # actionable or Forge applies it twice.
        plan = per_line_assign(
            ["left <lora:style:0.8>", "right <lora:style:0.8>"],
            loras("style"),
        )
        self.assertEqual(plan.common, {(STYLE, 0.8)})
        self.assertEqual(plan.region_sets, [frozenset(), frozenset()])
        self.assertFalse(plan.useful)
        self.assertEqual(plan.duplicated_units, {(STYLE, 0.8)})
        self.assertTrue(plan.needs_dedupe)
        self.assertTrue(plan.actionable)

    def test_tag_on_two_of_three_lines_is_duplicated(self):
        plan = per_line_assign(
            ["a <lora:style:1>", "b <lora:style:1>", "c"],
            loras("style"),
        )
        self.assertEqual(plan.duplicated_units, {(STYLE, 1.0)})

    def test_tag_twice_on_one_line_is_duplicated(self):
        plan = per_line_assign(
            ["left <lora:style:0.8> <lora:style:0.8>", "right"],
            loras("style"),
        )
        self.assertEqual(plan.duplicated_units, {(STYLE, 0.8)})
        self.assertTrue(plan.actionable)

    def test_single_occurrence_tag_is_not_duplicated(self):
        plan = per_line_assign(
            ["left <lora:a:0.8>", "right <lora:b:0.8>"],
            loras("a", "b"),
        )
        self.assertEqual(plan.duplicated_units, set())
        self.assertFalse(plan.needs_dedupe)

    def test_no_tags_at_all_returns_none(self):
        self.assertIsNone(per_line_assign(["left", "right"], loras("a")))

    def test_one_side_without_lora(self):
        plan = per_line_assign(["left <lora:a:1>", "right"], loras("a"))
        self.assertEqual(plan.region_sets[0], frozenset({(A, 1.0)}))
        self.assertEqual(plan.region_sets[1], frozenset())
        self.assertTrue(plan.useful)

    def test_tag_without_weight_means_1(self):
        plan = per_line_assign(["left <lora:a>", "right"], loras("a"))
        self.assertEqual(plan.region_sets[0], frozenset({(A, 1.0)}))


class ExplicitTest(unittest.TestCase):
    def test_explicit_takes_priority_over_per_line(self):
        plan = build_plan(
            ["left <lora:a:1>", "right <lora:b:1>"],
            loras("a", "b"),
            region_loras=[["b"], ["a"]],
        )
        self.assertEqual(plan.source, "explicit")
        self.assertEqual(plan.region_sets[0], frozenset({(B, 1.0)}))
        self.assertEqual(plan.region_sets[1], frozenset({(A, 1.0)}))

    def test_explicit_covers_every_weight_variant_of_the_name(self):
        plan = build_plan(
            ["left <lora:style:0.5>", "right <lora:style:1.0>"],
            loras("style"),
            region_loras=[["style"], []],
        )
        self.assertEqual(
            plan.region_sets[0], frozenset({(STYLE, 0.5), (STYLE, 1.0)})
        )
        self.assertEqual(plan.region_sets[1], frozenset())

    def test_explicit_region_count_mismatch_raises(self):
        with self.assertRaises(ValueError):
            build_plan(["left", "right"], loras("a"), region_loras=[["a"]])

    def test_no_tags_and_no_explicit_is_none_plan(self):
        plan = build_plan(["left", "right"], loras("a"))
        self.assertEqual(plan.source, "none")
        self.assertFalse(plan.useful)
        self.assertFalse(plan.actionable)

    def test_explicit_empty_assignment_with_style_on_every_line(self):
        # Generator form for two LoRA-less characters: region_loras names
        # nobody, the style tag is written on both lines.
        plan = build_plan(
            ["left <lora:style:0.8>", "right <lora:style:0.8>"],
            loras("style"),
            region_loras=[[], []],
        )
        self.assertEqual(plan.source, "explicit")
        self.assertEqual(plan.common, {(STYLE, 0.8)})
        self.assertFalse(plan.useful)
        self.assertEqual(plan.duplicated_units, {(STYLE, 0.8)})
        self.assertTrue(plan.actionable)

    def test_explicit_common_written_once_is_not_actionable(self):
        # A shared LoRA written once (e.g. Forge Couple's Common) has no
        # duplicate registration to correct and nothing to separate.
        plan = build_plan(
            ["left <lora:style:0.8>", "right"],
            loras("style"),
            region_loras=[[], []],
        )
        self.assertEqual(plan.common, {(STYLE, 0.8)})
        self.assertEqual(plan.duplicated_units, set())
        self.assertFalse(plan.actionable)


if __name__ == "__main__":
    unittest.main()
