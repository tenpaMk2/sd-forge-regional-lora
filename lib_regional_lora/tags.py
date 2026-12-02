"""Parsing of <lora:...> tags (pure python, no Forge import)."""

import re

# Same shape as A1111's extra network syntax: <lora:name[:args...]>
LORA_TAG_RE = re.compile(r"<lora:([^:>]+)(?::([^>]*))?>", re.IGNORECASE)


def lora_tags_in(text: str) -> list[tuple[str, float]]:
    """Every <lora:...> tag in `text` as (name, weight), in order.

    The weight is the tag's first argument (the multiplier Forge registers
    the LoRA with); a tag without one means 1.0. Duplicates are kept: how
    often a tag is written is part of its meaning for the assignment.
    """
    out: list[tuple[str, float]] = []
    for m in LORA_TAG_RE.finditer(text or ""):
        name = m.group(1).strip()
        if not name:
            continue
        weight = 1.0
        args = (m.group(2) or "").split(":")
        if args and args[0].strip():
            try:
                weight = float(args[0])
            except ValueError:
                weight = 1.0
        out.append((name, weight))
    return out


def lora_names_in(text: str) -> list[str]:
    """Names of every <lora:...> tag in `text`, in order, de-duplicated."""
    seen: list[str] = []
    for name, _weight in lora_tags_in(text):
        if name not in seen:
            seen.append(name)
    return seen


def strip_lora_tags(text: str) -> str:
    return LORA_TAG_RE.sub("", text or "")
