"""Switching the strength of Forge Neo's on-the-fly LoRA patches.

Forge Neo (backend/patcher/base.py) stores an on-the-fly LoRA as
OnlineLoRAPatch(name=<lora file path>, key, patch=[[strength, adapter, strength_model, offset, fn]])
inside ModelPatcher.weight_wrapper_patches and appends the same objects to every
layer's `weight_function`, which is evaluated on each forward. Writing patch[0][0]
therefore changes the LoRA strength for the next forward - the built-in
extensions-builtin/sd_forge_lora_schedule does exactly this (`lora.patch[0][0] = w`).
"""

from __future__ import annotations

from typing import Iterable


def _is_online_patch(obj) -> bool:
    patch = getattr(obj, "patch", None)
    return (
        hasattr(obj, "name") and isinstance(patch, list) and len(patch) > 0
        and isinstance(patch[0], (list, tuple)) and len(patch[0]) >= 1
    )


def collect_online_patches(patcher) -> list:
    """All OnlineLoRAPatch objects reachable from a ModelPatcher: its weight_wrapper_patches
    and the weight_function / bias_function lists already attached to its modules."""
    found: dict[int, object] = {}
    wrappers = getattr(patcher, "weight_wrapper_patches", None) or {}
    for lst in wrappers.values():
        for p in lst:
            if _is_online_patch(p):
                found[id(p)] = p
    model = getattr(patcher, "model", None)
    if model is not None and hasattr(model, "modules"):
        for m in model.modules():
            for attr in ("weight_function", "bias_function"):
                for p in getattr(m, attr, None) or []:
                    if _is_online_patch(p):
                        found[id(p)] = p
    return list(found.values())


def _norm_path(p) -> str:
    return str(p).replace("\\", "/").lower()


def _unit_of(key, weight) -> tuple:
    return (_norm_path(key), round(float(weight), 6))


class StrengthController:
    """Remembers the original strengths and toggles LoRA tags (units) on/off.

    A unit is one tag: (LoRA key, weight). Forge registers one patch object
    per (tag occurrence, model weight): a LoRA written once already owns
    hundreds of patch objects, one per layer it touches. A tag written
    twice therefore shows up as two patch objects with the same name,
    strength AND layer key. While a unit is active, each of its patches is
    set to original / (number of patches sharing its layer key), so the
    tag is effective exactly once at its written weight. Patches whose
    unit is not managed here are never touched.
    """

    def __init__(self, patches: Iterable, units: set):
        self.units = {_unit_of(k, w) for k, w in units}
        # Duplicate registrations of the same tag: same name, same
        # strength, same layer key.
        dup_count: dict[tuple, int] = {}
        for p in patches:
            dk = (_norm_path(p.name), round(float(p.patch[0][0]), 6), getattr(p, "key", None))
            dup_count[dk] = dup_count.get(dk, 0) + 1
        groups: dict[tuple, list] = {}
        for p in patches:
            g = _unit_of(p.name, p.patch[0][0])
            if g in self.units:
                groups.setdefault(g, []).append(p)
        self.patches = [p for g in groups.values() for p in g]
        self.original = {id(p): p.patch[0][0] for p in self.patches}
        self._scale = {}
        for p in self.patches:
            dk = (_norm_path(p.name), round(float(self.original[id(p)]), 6), getattr(p, "key", None))
            self._scale[id(p)] = 1.0 / dup_count[dk]
        self._patch_unit = {}
        for g, ps in groups.items():
            for p in ps:
                self._patch_unit[id(p)] = g
        self.current: frozenset | None = None

    @property
    def keys_present(self) -> set:
        return {_norm_path(p.name) for p in self.patches}

    def group_info(self) -> list[str]:
        """One entry per managed unit: '<name>@<strength> x<registrations>' -
        how many times the tag was registered (its strength is divided over
        that many duplicate patches per layer)."""
        regs: dict[tuple, int] = {}
        for p in self.patches:
            g = self._patch_unit[id(p)]
            r = round(1.0 / self._scale[id(p)])
            regs[g] = max(regs.get(g, 0), r)
        return [
            f"{g[0].rsplit('/', 1)[-1]}@{g[1]:g} x{c}"
            for g, c in sorted(regs.items())
        ]

    def apply(self, active_units) -> None:
        """Units in `active_units` get their written weight (divided over
        their duplicate patches); the other managed units get 0."""
        active = frozenset(_unit_of(k, w) for k, w in active_units)
        if active == self.current:
            return
        for p in self.patches:
            p.patch[0][0] = (
                self.original[id(p)] * self._scale[id(p)]
                if self._patch_unit[id(p)] in active
                else 0.0
            )
        self.current = active

    def restore(self) -> None:
        for p in self.patches:
            p.patch[0][0] = self.original[id(p)]
        self.current = None


# ---- optional speed-up: skip zero-strength patches entirely ---------------------------

_SKIP_STATE = {"cls": None, "orig": None}


def install_skip_zero(cls) -> None:
    """Wrap OnlineLoRAPatch.__call__ so a patch whose strength is 0 returns the weight
    untouched instead of computing a zero delta (merge_lora_to_weight would still do the
    up@down matmul). Class-level, reversible."""
    if _SKIP_STATE["cls"] is not None:
        return
    orig = cls.__call__

    def __call__(self, weight):
        try:
            if all(entry[0] == 0 and (len(entry) < 3 or entry[2] == 1.0) for entry in self.patch):
                return weight
        except Exception:
            pass
        return orig(self, weight)

    __call__._regional_lora = True
    cls.__call__ = __call__
    _SKIP_STATE.update(cls=cls, orig=orig)


def uninstall_skip_zero() -> None:
    cls, orig = _SKIP_STATE["cls"], _SKIP_STATE["orig"]
    if cls is not None and getattr(cls.__call__, "_regional_lora", False):
        cls.__call__ = orig
    _SKIP_STATE.update(cls=None, orig=None)
