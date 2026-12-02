"""Decide which LoRA belongs to which Forge Couple region (pure python).

The assignment unit is a tag: a LoRA name together with the weight written
in the tag. The rule is deliberately simple - a tag applies only to the
region whose line it is written on, and a tag written on every line is
common (active everywhere). The same LoRA written with different weights
on different lines is therefore a different tag per line, and each region
gets exactly the weight written for it. There is no name matching against
the region text and no guessing.

Forge registers one LoRA patch per tag occurrence, so a tag written on
several lines would apply several times over if left alone. The strength
controller therefore groups the registered patches by tag and divides by
the group size, so an identical tag is effective exactly once, at its
written weight, wherever it applies.

Priority:
 1. explicit  : region_loras given through the API / UI (names, per region;
                covers every weight variant of that name found in the prompt)
 2. per_line  : the <lora:...> tags written on each line of the prompt
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .tags import lora_tags_in

# A unit is one tag: (LoRA key, weight). Weights are rounded so that a tag
# and the patch Forge registered for it compare equal.
Unit = tuple[str, float]


def _unit(key: str, weight: float) -> Unit:
    return (key, round(float(weight), 6))


@dataclass
class LoraInfo:
    key: str                      # unique key = file path (OnlineLoRAPatch.name)
    names: list[str]              # mentioned name, alias, file stem ... used for matching

    def matches_name(self, name: str) -> bool:
        n = name.strip().lower()
        return any(n == x.lower() for x in self.names) or n == self.key.lower()


@dataclass
class RegionPlan:
    n_regions: int
    region_sets: list[frozenset]                 # active regional units per region
    common: set = field(default_factory=set)     # units active everywhere
    source: str = ""                             # explicit / per_line / none
    notes: list[str] = field(default_factory=list)
    # Units whose tag is written more than once in the whole prompt (on
    # several lines, or twice on one line). Forge registers one patch per
    # occurrence, so without the strength controller these would apply
    # several times over even when there is nothing to separate regionally.
    duplicated_units: set = field(default_factory=set)

    @property
    def regional_keys(self) -> set:
        out = set()
        for s in self.region_sets:
            out |= {k for k, _w in s}
        return out

    @property
    def all_units(self) -> set:
        out = set(self.common)
        for s in self.region_sets:
            out |= set(s)
        return out

    @property
    def useful(self) -> bool:
        """Only worth the extra passes if at least two regions differ."""
        return bool(self.regional_keys) and len(set(self.region_sets)) >= 2

    @property
    def needs_dedupe(self) -> bool:
        """A tag written more than once needs the strength controller even
        when no region differs from another: otherwise Forge applies the
        duplicate registrations on top of each other and the LoRA ends up
        stronger than its written weight (e.g. a style LoRA written on
        every line, with no character LoRA to separate at all)."""
        return bool(self.duplicated_units)

    @property
    def actionable(self) -> bool:
        """Worth installing the controller / sampler at all."""
        return self.useful or self.needs_dedupe

    def describe(self, short=lambda k: k) -> str:
        # A LoRA with a single tag in the plan is shown by name; a LoRA
        # split into several tags (different weights) is shown per tag.
        counts: dict[str, int] = {}
        for unit in self.all_units:
            counts[unit[0]] = counts.get(unit[0], 0) + 1

        def label(unit: Unit) -> str:
            key, weight = unit
            return short(key) if counts[key] == 1 else f"{short(key)}@{weight:g}"

        parts = []
        for i, s in enumerate(self.region_sets):
            parts.append(f"r{i + 1}=[{','.join(sorted(label(u) for u in s))}]")
        parts.append(f"common=[{','.join(sorted(label(u) for u in self.common))}]")
        parts.append(f"by={self.source}")
        return " ".join(parts)


def unit_counts_in_line(line: str, loras: list[LoraInfo]) -> dict:
    """How many times each unit's tag is written on `line` (a tag written
    twice on one line counts twice). Tags naming a LoRA that is not loaded
    are ignored."""
    out: dict = {}
    for name, weight in lora_tags_in(line):
        info = next((l for l in loras if l.matches_name(name)), None)
        if info is not None:
            unit = _unit(info.key, weight)
            out[unit] = out.get(unit, 0) + 1
    return out


def units_in_line(line: str, loras: list[LoraInfo]) -> set:
    """The set of units (LoRA key, weight) whose tags are written on `line`.
    Tags naming a LoRA that is not loaded are ignored."""
    return set(unit_counts_in_line(line, loras))


def _duplicated_units(raw_lines: list[str], loras: list[LoraInfo]) -> set:
    """Units whose tag occurs more than once in the whole prompt."""
    total: dict = {}
    for line in raw_lines:
        for unit, count in unit_counts_in_line(line, loras).items():
            total[unit] = total.get(unit, 0) + count
    return {unit for unit, count in total.items() if count >= 2}


def per_line_assign(raw_lines: list[str], loras: list[LoraInfo]) -> RegionPlan | None:
    """Use the tags written on each line: a tag applies to the regions whose
    lines it is written on. A tag written on every line is common. Returns
    None when no line carries any tag at all (nothing to assign).

    Tags collected at the very end of the prompt sit on the last line, so
    they are treated as the last region's tags. That is the rule working as
    specified, not a special case."""
    per_line = [units_in_line(line, loras) for line in raw_lines]
    if not any(per_line):
        return None
    n = len(raw_lines)
    sets: list[set] = [set() for _ in range(n)]
    common: set = set()
    units: set = set()
    for s in per_line:
        units |= s
    for unit in units:
        hits = [i for i in range(n) if unit in per_line[i]]
        if len(hits) == n:
            common.add(unit)
        else:
            for i in hits:
                sets[i].add(unit)
    return RegionPlan(
        n, [frozenset(s) for s in sets], common, "per_line",
        duplicated_units=_duplicated_units(raw_lines, loras),
    )


def explicit_assign(region_loras, n_regions: int, loras: list[LoraInfo],
                    raw_lines: list[str] | None = None) -> RegionPlan:
    if len(region_loras) != n_regions:
        raise ValueError(
            f"region_loras has {len(region_loras)} entries but there are {n_regions} regions"
        )
    # Explicit entries name LoRAs, not tags: an entry covers every tag of
    # that LoRA found in the prompt (any weight).
    units_by_key: dict[str, set] = {}
    if raw_lines:
        for line in raw_lines:
            for unit in units_in_line(line, loras):
                units_by_key.setdefault(unit[0], set()).add(unit)
    sets: list[set] = [set() for _ in range(n_regions)]
    notes: list[str] = []
    for i, names in enumerate(region_loras):
        for name in names:
            info = next((l for l in loras if l.matches_name(name)), None)
            if info is None:
                notes.append(f"region {i + 1}: LoRA not loaded: {name}")
                continue
            sets[i] |= units_by_key.get(info.key, set())
    assigned = set().union(*sets) if sets else set()
    all_units = set().union(*units_by_key.values()) if units_by_key else set()
    common = all_units - assigned
    duplicated = _duplicated_units(raw_lines, loras) if raw_lines else set()
    return RegionPlan(
        n_regions, [frozenset(s) for s in sets], common, "explicit", notes,
        duplicated_units=duplicated,
    )


def parse_region_loras(value) -> list[list[str]] | None:
    """API/UI value -> list (per region) of LoRA names. Accepts a list, a JSON string,
    or '' / None (= not given). Entries may be bare names or full <lora:..> tags."""
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        value = json.loads(value)
    if isinstance(value, dict):
        value = value.get("region_loras")
    if not isinstance(value, list):
        raise ValueError("region_loras must be a list of lists")
    out = []
    for region in value:
        if isinstance(region, str):
            region = [region]
        names = []
        for item in region:
            item = str(item).strip()
            tags = lora_tags_in(item)
            names.append(tags[0][0] if tags else item)
        out.append(names)
    return out


def build_plan(raw_lines: list[str], loras: list[LoraInfo],
               region_loras=None) -> RegionPlan:
    """Priority: explicit region_loras, then the tags written on each line."""
    n = len(raw_lines)
    if region_loras is not None:
        return explicit_assign(region_loras, n, loras, raw_lines=raw_lines)
    plan = per_line_assign(raw_lines, loras)
    if plan is not None:
        return plan
    return RegionPlan(n, [frozenset() for _ in range(n)], set(), "none")
