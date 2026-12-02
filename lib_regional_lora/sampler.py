"""The sampling hook: one model pass per distinct regional LoRA set, composited by mask.

Hook point (same one sd-webui-regional-prompter uses on Forge Neo):
backend.sampling.sampling_function.calc_cond_uncond_batch(model, cond, uncond, x_in, timestep, model_options)
-> (cond_pred, uncond_pred). sampling_function_inner looks it up as a module global on
each call, so replacing the module attribute is enough.

The behaviour is fixed: splitting covers all sampling steps, the negative
(uncond) pass is run per region just like the positive pass, and region
borders are not feathered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from .masks import broadcast_to, pass_weights


@dataclass
class RegionalRun:
    controller: object                       # patches.StrengthController (unet side)
    region_masks: torch.Tensor               # [R, Hpx, Wpx]
    region_sets: list                        # per region frozenset of units
    common_units: frozenset = frozenset()    # units active in every pass
    before_first_pass: Optional[Callable] = None
    # runtime
    _cache: dict = field(default_factory=dict)
    _started: bool = False
    calls: int = 0
    passes: int = 0

    def weights_for(self, x: torch.Tensor):
        hw = (x.shape[-2], x.shape[-1])
        if hw not in self._cache:
            self._cache[hw] = pass_weights(self.region_masks, self.region_sets, hw)
        return self._cache[hw]


STATE: dict = {"run": None}


def regional_calc(run: RegionalRun, original, model, cond, uncond, x_in, timestep, model_options):
    ctl = run.controller
    if not run._started:
        run._started = True
        if run.before_first_pass is not None:
            run.before_first_pass()

    run.calls += 1
    sets, weights = run.weights_for(x_in)
    if len(sets) == 1:
        ctl.apply(sets[0] | run.common_units)
        try:
            return original(model, cond, uncond, x_in, timestep, model_options)
        finally:
            ctl.restore()

    out_c = torch.zeros_like(x_in)
    out_u = torch.zeros_like(x_in)
    try:
        for s, w in zip(sets, weights):
            ctl.apply(s | run.common_units)
            c, u = original(model, cond, uncond, x_in, timestep, model_options)
            run.passes += 1
            wb = broadcast_to(w, x_in)
            out_c += c * wb
            if uncond is not None:
                out_u += u * wb
    finally:
        ctl.restore()
    return out_c, out_u


def make_hook(original):
    def calc_cond_uncond_batch(model, cond, uncond, x_in, timestep, model_options):
        run = STATE["run"]
        if run is None or cond is None:
            return original(model, cond, uncond, x_in, timestep, model_options)
        return regional_calc(run, original, model, cond, uncond, x_in, timestep, model_options)

    calc_cond_uncond_batch._regional_lora_original = original
    return calc_cond_uncond_batch


def install(module) -> None:
    """Idempotent. Chains on top of whatever is there (e.g. Regional Prompter's hook)."""
    current = module.calc_cond_uncond_batch
    if getattr(current, "_regional_lora_original", None) is not None:
        return
    module.calc_cond_uncond_batch = make_hook(current)


def uninstall(module) -> None:
    current = module.calc_cond_uncond_batch
    orig = getattr(current, "_regional_lora_original", None)
    if orig is not None:
        module.calc_cond_uncond_batch = orig
