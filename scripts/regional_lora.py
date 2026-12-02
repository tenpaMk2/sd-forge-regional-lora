"""Regional LoRA for Forge Couple (Forge Neo, Anima).

For every sampling step, the DiT is run once per distinct set of character LoRAs, with only
that set's on-the-fly LoRA patches at full strength (others at 0), and the predictions are
composited with the Forge Couple region masks. Forge Couple's own cross-attention region
prompting stays active in every pass.

Which LoRA belongs to which region is read from the prompt itself: a LoRA tag
applies only to the region whose line it is written on, and a tag written on
every line (or on no line) applies everywhere. The assignment can also be
given explicitly with the region_loras argument. There is no name matching.

This extension is disabled by default: it does nothing until Enable is
checked in the txt2img accordion (or argument 0 is true via the API).
"""

import os

import gradio as gr

from modules import scripts

from lib_regional_lora import log
from lib_regional_lora import sampler as rl_sampler
from lib_regional_lora.assign import build_plan, parse_region_loras, units_in_line
from lib_regional_lora.basic import basic_layout
from lib_regional_lora.patches import (
    StrengthController,
    collect_online_patches,
    install_skip_zero,
    uninstall_skip_zero,
)
from lib_regional_lora import forge_glue as glue

VERSION = "0.1.0"
INFOTEXT_KEY = "Regional LoRA"


def _short(key: str) -> str:
    return os.path.splitext(str(key).replace("\\", "/").rsplit("/", 1)[-1])[0]


class RegionalLoRA(scripts.Script):
    def __init__(self):
        self._controllers = []

    def title(self):
        return "Regional LoRA"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Accordion(open=False, label=f"{self.title()} v{VERSION}"):
            enable = gr.Checkbox(value=False, label="Enable (works together with Forge Couple, Anima only)")
            region_loras = gr.Textbox(value="", lines=2, label='Region LoRAs (optional JSON, one list per Forge Couple region) e.g. [["chloe_a"],["illya_b"]]')
        return [enable, region_loras]

    # ------------------------------------------------------------------------------
    def _reset(self):
        rl_sampler.STATE["run"] = None
        for c in self._controllers:
            try:
                c.restore()
            except Exception:
                pass
        self._controllers = []
        uninstall_skip_zero()

    def _fail(self, p, msg):
        log(msg, level="ERROR")
        p.extra_generation_params[INFOTEXT_KEY] = f"ERROR: {msg}"

    def process_before_every_sampling(self, p, enable=False, region_loras="", *args, **kwargs):
        self._reset()
        if not enable:
            return
        if getattr(p, "_ad_inner", False):
            return

        fc, fc_args = glue.find_forge_couple(p)
        if fc is None or not fc_args or not fc_args.get("enable"):
            return
        couples = getattr(fc, "couples", None)
        if not couples or not getattr(fc, "valid", False):
            return
        if fc_args.get("disable_hr") and getattr(fc, "is_hr", False):
            return
        if not glue.is_anima(p):
            log("model is not Anima - skipped (only Anima is supported)")
            return

        mode = fc_args.get("mode")
        if mode not in ("Advanced", "Basic"):
            log(f"Forge Couple mode '{mode}' is not supported (Advanced / Basic only) - skipped")
            return

        width = p.hr_upscale_to_x if getattr(fc, "is_hr", False) else p.width
        height = p.hr_upscale_to_y if getattr(fc, "is_hr", False) else p.height

        loras = glue.loaded_lora_infos()
        if not loras:
            return
        try:
            explicit = parse_region_loras(region_loras)
        except Exception as e:
            self._fail(p, f"bad region_loras: {e}")
            return

        raw_lines = glue.raw_prompt_lines(p, fc_args.get("separator", ""))

        # ---- Region layout: plan (LoRA sets per region), sampler masks and
        # ---- the text-encoder entries, all in Forge Couple's own order.
        from lib_regional_lora.masks import (
            mask_from_rect_px,
            region_masks_from_mapping,
            tile_masks_from_basic_layout,
        )

        if mode == "Advanced":
            mapping = fc_args.get("mapping") or []
            if len(mapping) != len(couples):
                log("mapping / region count mismatch - skipped", level="WARN")
                return
            lines = raw_lines if len(raw_lines) == len(couples) else couples
            try:
                plan = build_plan(lines, loras, region_loras=explicit)
            except Exception as e:
                self._fail(p, f"bad region_loras: {e}")
                return
            region_masks = region_masks_from_mapping(mapping, width, height)
            te_entries = [
                (
                    couples[i],
                    region_masks[i],
                    plan.region_sets[i] | plan.common,
                )
                for i in range(len(couples))
            ]
        else:  # Basic: reproduce Forge Couple's equal tiles with its own formula
            background = fc_args.get("background")
            if background not in ("None", "First Line", "Last Line"):
                background = "None"
            bg_weight_arg = fc_args.get("background_weight")
            bg_weight = float(bg_weight_arg) if isinstance(bg_weight_arg, (int, float)) else 0.5
            layout = basic_layout(
                len(couples), width, height,
                fc_args.get("direction") == "Horizontal",
                background, bg_weight,
            )
            if layout is None:
                log("not enough lines for Forge Couple Basic - skipped", level="WARN")
                return
            lines = raw_lines if len(raw_lines) == len(couples) else couples
            tile_lines = [lines[e.line_index] for e in layout.tiles]
            try:
                plan = build_plan(tile_lines, loras, region_loras=explicit)
            except Exception as e:
                self._fail(p, f"bad region_loras: {e}")
                return
            if plan.source == "per_line" and layout.background_entry is not None:
                # Tags written on the background line are common: that line
                # applies to the whole image, so its tags do too.
                bg_units = units_in_line(
                    lines[layout.background_entry.line_index], loras
                )
                if bg_units:
                    plan.region_sets = [
                        frozenset(s - bg_units) for s in plan.region_sets
                    ]
                    plan.common = set(plan.common) | bg_units
            region_masks = tile_masks_from_basic_layout(layout, width, height)
            te_entries = []
            for e in layout.entries:
                mask = mask_from_rect_px(e.rect_px, e.weight, width, height)
                # The background entry is encoded with the common tags only
                # (no regional tag active); it is not a sampler region.
                lora_set = (
                    frozenset(plan.common)
                    if e.is_background
                    else plan.region_sets[e.tile_index] | plan.common
                )
                te_entries.append((couples[e.line_index], mask, lora_set))

        if not plan.actionable:
            log(f"nothing to separate ({plan.describe(_short)}) - normal Forge Couple")
            return
        dedupe_only = not plan.useful
        if dedupe_only:
            # No region differs from another (e.g. no character LoRAs at
            # all), but a tag is written on several lines - Forge would
            # apply it once per line. The controller below divides the
            # duplicate registrations back to the written weight; the
            # sampler collapses the identical region sets into one pass.
            log(
                "no regions to separate, correcting duplicated tags only "
                f"({plan.describe(_short)})"
            )

        if not glue.online_lora_enabled():
            self._fail(p, "on-the-fly LoRA is OFF. Turn on the fp16 LoRA / 'Patch LoRAs on-the-fly' setting (Diffusion in Low Bits -> Automatic (fp16 LoRA)) and reload the model")
            return

        unet = p.sd_model.forge_objects.unet
        ctl = StrengthController(collect_online_patches(unet), plan.all_units)
        missing = {k.replace("\\", "/").lower() for k in plan.regional_keys} - ctl.keys_present
        if not ctl.patches:
            self._fail(p, "no on-the-fly LoRA patches found on the DiT (is the model loaded with fp16 LoRA?)")
            return
        if missing:
            log(f"no DiT patches for: {', '.join(_short(m) for m in missing)}", level="WARN")
        log(f"DiT patch groups: {', '.join(ctl.group_info())}")
        self._controllers.append(ctl)

        try:
            from backend.patcher.base import OnlineLoRAPatch
            install_skip_zero(OnlineLoRAPatch)
        except Exception as e:
            log(f"skip-zero not installed: {e}", level="WARN")

        # The text-encoder side is always split per region: Anima LoRAs also
        # act on the text encoder, so each entry is re-encoded with only its
        # own LoRAs and Forge Couple is re-patched with those conds.
        before_first = None
        te_note = "off"
        te_ctl = StrengthController(collect_online_patches(p.sd_model.forge_objects.clip.patcher), plan.all_units)
        if te_ctl.patches:
            self._controllers.append(te_ctl)
            try:
                our_args = glue.encode_entries_with_lora(p, te_entries, te_ctl, width, height)
                before_first = lambda: glue.repatch_forge_couple(unet, our_args, width, height)
                te_note = "on"
            except Exception as e:
                log(f"text-encoder split failed, using Forge Couple's conds: {e}", level="WARN")
                te_note = "failed"
        else:
            te_note = "no TE patches"

        run = rl_sampler.RegionalRun(
            controller=ctl,
            region_masks=region_masks,
            region_sets=plan.region_sets,
            common_units=frozenset(plan.common),
            before_first_pass=before_first,
        )
        from backend.sampling import sampling_function as sf
        rl_sampler.install(sf)
        rl_sampler.STATE["run"] = run

        summary = f"{plan.describe(_short)} te={te_note}"
        if dedupe_only:
            summary += " dedupe-only"
        p.extra_generation_params[INFOTEXT_KEY] = summary
        log(summary)

    def postprocess_batch(self, p, *args, **kwargs):
        self._reset()

    def postprocess(self, p, processed, *args):
        self._reset()
