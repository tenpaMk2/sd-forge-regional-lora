"""Unit tests for the strength controller's tag grouping (pure python).

Run from the repository root:  python -m unittest discover -s tests

Forge registers one patch per tag occurrence. The controller groups the
patches by tag (LoRA name + registered strength) and divides the strength
by the group size, so an identical tag written several times is effective
exactly once.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib_regional_lora.patches import StrengthController

X = "/loras/x.safetensors"
Y = "/loras/y.safetensors"


class FakePatch:
    def __init__(self, name, strength, key="layer0"):
        self.name = name
        self.key = key
        self.patch = [[strength, None]]


class ControllerTest(unittest.TestCase):
    def test_duplicate_patches_are_divided(self):
        # The same tag <lora:x:0.8> written on two lines registers two
        # patch objects for the same layer: they are divided.
        p1, p2 = FakePatch(X, 0.8), FakePatch(X, 0.8)
        ctl = StrengthController([p1, p2], {(X, 0.8)})
        ctl.apply({(X, 0.8)})
        self.assertAlmostEqual(p1.patch[0][0], 0.4)
        self.assertAlmostEqual(p2.patch[0][0], 0.4)
        ctl.restore()
        self.assertAlmostEqual(p1.patch[0][0], 0.8)
        self.assertAlmostEqual(p2.patch[0][0], 0.8)

    def test_layers_of_one_registration_are_not_divided(self):
        # One registration owns one patch object per layer it touches;
        # different layer keys are not duplicates of each other.
        p1 = FakePatch(X, 0.8, key="layer0")
        p2 = FakePatch(X, 0.8, key="layer1")
        ctl = StrengthController([p1, p2], {(X, 0.8)})
        ctl.apply({(X, 0.8)})
        self.assertAlmostEqual(p1.patch[0][0], 0.8)
        self.assertAlmostEqual(p2.patch[0][0], 0.8)

    def test_regional_unit_toggles_its_own_patches(self):
        px = FakePatch(X, 0.5)   # <lora:x:0.5> on line 1
        py = FakePatch(X, 1.0)   # <lora:x:1.0> on line 2 (same LoRA!)
        ctl = StrengthController([px, py], {(X, 0.5), (X, 1.0)})
        ctl.apply({(X, 0.5)})
        self.assertAlmostEqual(px.patch[0][0], 0.5)
        self.assertAlmostEqual(py.patch[0][0], 0.0)
        ctl.apply({(X, 1.0)})
        self.assertAlmostEqual(px.patch[0][0], 0.0)
        self.assertAlmostEqual(py.patch[0][0], 1.0)

    def test_unmanaged_patches_are_never_touched(self):
        px = FakePatch(X, 0.8)
        py = FakePatch(Y, 0.7)
        ctl = StrengthController([px, py], {(X, 0.8)})
        ctl.apply(set())
        self.assertAlmostEqual(px.patch[0][0], 0.0)
        self.assertAlmostEqual(py.patch[0][0], 0.7)


if __name__ == "__main__":
    unittest.main()
