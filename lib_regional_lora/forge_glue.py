"""Everything that touches Forge Neo / Forge Couple objects. Imported only inside Forge."""

from __future__ import annotations

import os

from . import log
from .assign import LoraInfo

FC_TITLE = "Forge Couple"
# Forge Couple's process_before_every_sampling signature (scripts/forge_couple.py @ c7884e8):
# enable, disable_hr, mode, separator, direction, background, background_weight, mapping,
# common_parser, common_debug, def_in_prompt, ...
FC_ARG_NAMES = ("enable", "disable_hr", "mode", "separator", "direction", "background",
                "background_weight", "mapping", "common_parser", "common_debug", "def_in_prompt")


def find_forge_couple(p):
    """-> (script_instance, args_dict) or (None, None)."""
    runner = getattr(p, "scripts", None)
    if runner is None:
        return None, None
    for s in getattr(runner, "alwayson_scripts", []):
        try:
            title = s.title()
        except Exception:
            continue
        if title == FC_TITLE:
            raw = list(p.script_args[s.args_from:s.args_to])
            return s, dict(zip(FC_ARG_NAMES, raw))
    return None, None


def is_anima(p) -> bool:
    try:
        return p.sd_model.model_config.huggingface_repo.endswith("Anima")
    except Exception:
        return False


def loaded_lora_infos() -> list[LoraInfo]:
    import networks  # extensions-builtin/sd_forge_lora

    out = []
    seen = set()
    for net in list(getattr(networks, "loaded_networks", [])):
        disk = net.network_on_disk
        fn = str(disk.filename)
        if fn in seen:
            # One entry per tag occurrence: the same LoRA written on several
            # lines appears several times. The assignment works on LoRAs, so
            # keep only the first entry per file.
            continue
        seen.add(fn)
        stem = os.path.splitext(os.path.basename(fn))[0]
        names = [n for n in dict.fromkeys([net.mentioned_name, net.name, getattr(disk, "alias", None), stem]) if n]
        out.append(LoraInfo(key=fn, names=names))
    return out


def raw_prompt_lines(p, separator: str) -> list[str]:
    sep = (separator or "").replace("\\n", "\n").replace("\\t", " ")
    if not sep.strip():
        sep = "\n"
    try:
        raw = p.all_prompts[p.iteration * p.batch_size]
    except Exception:
        raw = p.prompt if isinstance(p.prompt, str) else ""
    return [chunk.strip() for chunk in raw.split(sep)]


def online_lora_enabled() -> bool:
    try:
        from backend.args import dynamic_args
        return bool(dynamic_args.online_lora)
    except Exception:
        return False


def encode_entries_with_lora(p, entries, te_controller, width, height):
    """Encode each entry's prompt with only its LoRA set active on the
    text-encoder side and return Forge Couple style kwargs {cond_i, mask_i}.

    entries: list of (text, mask, lora_set) where mask is a [height, width]
    tensor (without the batch dimension Forge Couple adds). The entries are
    in Forge Couple's own order - for Basic mode this includes the background
    line as an extra full-image entry whose LoRA set is the common set.
    Uses Forge Couple's own helpers."""
    from lib_couple.mapping import text2cond
    from modules.prompt_parser import SdConditioning

    fc_args = {}
    try:
        for i, (text, mask, lora_set) in enumerate(entries):
            te_controller.apply(lora_set)
            cond_text = SdConditioning([text], False, width, height, None)
            fc_args[f"cond_{i + 1}"] = text2cond(p.sd_model, cond_text)
            fc_args[f"mask_{i + 1}"] = mask.unsqueeze(0)
    finally:
        te_controller.restore()
    return fc_args


def repatch_forge_couple(unet, fc_args, width, height):
    """Replace Forge Couple's Anima cross-attention patch with one that uses our conds."""
    from lib_couple.anima import AttentionCoupleAnima
    from lib_couple.mapping import empty_tensor

    AttentionCoupleAnima.unpatch()
    res = AttentionCoupleAnima.patch_dit(unet, empty_tensor(height, width), width, height, fc_args)
    if res is None:
        log("Forge Couple rejected the re-encoded masks; cross-attention left unpatched", level="ERROR")
    return res is not None
