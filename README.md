# Regional LoRA for Forge Couple

English | [日本語](README.ja.md)

<img src="icon.png" alt="Regional LoRA icon" width="128">

**Per-region LoRA assignment for [Forge Couple](https://github.com/Haoming02/sd-forge-couple), driven by your prompt text.**

When you generate two or three characters with Forge Couple, every LoRA in the prompt normally applies to the whole image, so character LoRAs bleed into each other. This extension fixes that: it runs the model once per region, each time with only that region's LoRAs at full strength (the other regions' LoRAs are set to 0), and composites the results with Forge Couple's region masks. The text encoder is also re-run per region, so each region's prompt is encoded with only its own LoRAs.

The assignment rule is deliberately simple:

> **A LoRA tag applies only to the region whose line it is written on. A tag written on every line (or in the common part) applies everywhere.**

There is no name matching and no guessing: what you write is what you get.

**This extension is disabled by default.** Installing it changes nothing about your generations until you enable it: check **Enable** in the Regional LoRA accordion in the txt2img tab (or pass `true` as argument 0 via the API).

## Requirements

- **Forge** (developed and tested against Forge Neo; exact tested revisions are listed at the bottom).
- **Forge Couple** installed, used in **Advanced or Basic mode**.
- **Anima-family models only.** The extension hooks the Anima DiT; with any other model it does nothing.
- **On-the-fly LoRA must be ON**: set "Diffusion in Low Bits" to `Automatic (fp16 LoRA)` and reload the model. If it is off, the extension logs an error into the image infotext (`Regional LoRA: ERROR: ...`) and generation continues normally.

## Installation

1. Clone this repository into your Forge `extensions/` folder:

   ```
   cd <your-forge-folder>/extensions
   git clone https://github.com/tenpaMk2/sd-forge-regional-lora.git sd-forge-regional-lora
   ```

2. Restart Forge.
3. In the txt2img tab, check that a **Regional LoRA** accordion appears.
4. Set "Diffusion in Low Bits" to `Automatic (fp16 LoRA)` and reload the model.

To uninstall, delete the folder and restart. This extension does not modify any Forge or Forge Couple files; it patches functions in memory at runtime and restores them afterwards.

## Usage

### 1. Basic form: write the tags on each region's line

Write each region's LoRA tags at the end of that region's line in the Forge Couple prompt. Write LoRAs that should apply to the whole image (style LoRAs, etc.) on **every** line.

```
masterpiece, best quality, 1girl, long hair, red dress, standing in a garden <lora:character_a:0.8> <lora:my_style:1.0>
masterpiece, best quality, 1girl, short hair, blue uniform, standing in a garden <lora:character_b:0.8> <lora:my_style:1.0>
```

Here `character_a` applies only to the left region, `character_b` only to the right region, and `my_style` (written on both lines) applies everywhere.

Notes:

- The weight in the tag is used as-is.
- A tag written on several lines is treated as a common LoRA (one assignment), so repeating common LoRAs on every line is the intended way to write them.
- This relies on the extension being enabled. If the extension is disabled or not installed, Forge itself does not deduplicate tags, so a LoRA written on every line may be applied multiple times. In that case, write the aggregated form (all tags once, at the end of the prompt) instead.
- Tags collected at the very end of the prompt (the style many tools produce) sit on the last line, so they are treated as **the last region's** tags. That is the rule working as specified, not a special case.
- A LoRA that is loaded but never written on any line is treated as common.

### 2. Explicit form: the `region_loras` parameter (API / UI)

Instead of writing tags per line, you can pass the assignment explicitly. In the txt2img UI this is the "Region LoRAs" field of the accordion; via the API it is argument 1 of the `regional lora` always-on script:

```json
"alwayson_scripts": {
  "regional lora": {
    "args": [true, [["character_a"], ["character_b"]]]
  }
}
```

Each inner list corresponds to one Forge Couple region, in order. Entries may be plain names or `<lora:name:weight>` tags (the weight is ignored; the weight in the prompt tag is used). Names are matched exactly (case-insensitively) against the LoRAs loaded by the prompt. An explicit assignment takes priority over the per-line form.

### 3. Turning it on and off

The extension starts **disabled**. Check **Enable** in the Regional LoRA accordion (or pass `true` as argument 0 via the API) to turn region splitting on. Uncheck it to turn it off; with Enable off, the extension does nothing at all.

## How the assignment is decided

In order of priority:

1. **Explicit** — `region_loras` was provided.
2. **Per-line** — tags are read from each line of the prompt, as described above.

That is all. The extension never guesses an assignment from LoRA file names.

The assignment unit is a **tag**: a LoRA name together with its weight.

- The same LoRA written with **different weights** on different lines is a
  different tag per line, so each region gets exactly the weight written
  for it (`<lora:style:0.5>` on the left line, `<lora:style:1.0>` on the
  right line works as written).
- The **identical tag** (same name and same weight) written several times —
  on several lines, or even twice on one line — is effective **exactly
  once**, at its written weight. Forge on its own would register one patch
  per occurrence and stack them; this extension divides the strength back
  down. To make a LoRA stronger in a region, raise the weight in the tag
  instead of writing the tag twice.
- The explicit `region_loras` parameter names LoRAs, not tags: an entry
  covers every weight variant of that LoRA found in the prompt.

When an assignment is active, the image infotext records it, e.g.:

```
Regional LoRA: r1=[character_a] r2=[character_b] common=[my_style] by=per_line
```

(Region names are shown as LoRA file stems. A LoRA split into several tags
is shown per tag, like `my_style@0.5`.)

## Script arguments (UI / API)

| # | Name | Default | Description |
|---|---|---|---|
| 0 | enable | `false` | Master switch for region splitting. The extension is off until you enable it. |
| 1 | region_loras | `""` | Explicit per-region assignment (list or JSON string). Empty = use the per-line form. |

That is all. The extension has no other arguments and no settings page entries: the negative pass is always run per region, splitting always covers all sampling steps, the text encoder is always split per region, and region borders are not feathered.

## Scope and known limitations

- Forge Couple **Advanced and Basic modes**. Without Forge Couple, the extension does nothing. In Basic mode the regions are Forge Couple's equal tiles; if a background line is used (First Line / Last Line), that line is treated as common — its LoRA tags apply everywhere, and the remaining lines are the regions, in order.
- **Anima-family models only.**
- Generation cost scales with the number of distinct LoRA combinations: roughly 2x for two regions, 3x for three. VRAM usage is almost unchanged, because regions are processed one at a time.
- Character features can still touch where regions physically overlap or touch in the image (for example, two heads pressed together). This extension removes LoRA-level mixing, not image-level contact.
- txt2img only. ADetailer / inpainting passes are not split.

## Tested with

- Forge Neo `neo` 5998fb39ea347dfe3a72a8ec88a971e909ed8738
- Forge Couple c7884e81623d7fcbf4c92e3aea14ced8b5b6aa74

## License

MIT License. See the `LICENSE` file in this repository.
