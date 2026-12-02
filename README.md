# Regional LoRA for Forge Couple

English | [日本語](README.ja.md)

![Regional LoRA icon](icon.png)

**Give each region of a [Forge Couple](https://github.com/Haoming02/sd-forge-couple) image its own LoRAs.**

Forge Couple lets you write a different prompt per region, but LoRAs apply to the whole image, so character LoRAs mix when you generate several characters. With this extension, a LoRA tag applies only to the region whose line it is written on.

## Requirements

- Forge Neo with Forge Couple
- **Anima models only**, txt2img only


## Installation

```
cd <your-forge-neo-folder>/extensions
git clone https://github.com/tenpaMk2/sd-forge-regional-lora.git sd-forge-regional-lora
```

Restart Forge Neo. The extension stays off until you check **Enable** in the **Regional LoRA** section of the txt2img tab. To uninstall, delete the folder and restart (no Forge Neo files are modified).

## Usage

Write your Forge Couple prompt one line per region, and put each region's LoRA tags at the end of its line:

```
1girl, long hair, red dress <lora:character_a:0.8> <lora:my_style:1.0>
1girl, short hair, blue uniform <lora:character_b:0.8> <lora:my_style:1.0>
```

> **A LoRA tag applies only to the region whose line it is written on. Write it on every line, and it applies everywhere.**

The assignment is recorded in the image infotext:

```
Regional LoRA: r1=[character_a] r2=[character_b] common=[my_style] by=per_line
```

That is all there is to it:

- Weights can differ per region (`<lora:my_style:0.5>` on the left line, `<lora:my_style:1.0>` on the right)
- The identical tag (same name, same weight) counts exactly once, however often it is written. To make a LoRA stronger, raise its weight instead of repeating the tag
- Tags collected at the very end of the prompt count as the last region's LoRAs
- A LoRA that is loaded but never written on any line applies to the whole image
- Your prompt text is never rewritten

## API

The extension is an always-on script named `regional lora` with two arguments: `[enable, region_loras]` (defaults `[false, ""]`). Pass per-region LoRA names in `region_loras` for an explicit assignment, which takes priority over the per-line form. There are no settings.

```json
"alwayson_scripts": {
  "regional lora": {
    "args": [true, [["character_a"], ["character_b"]]]
  }
}
```

## Limitations

- Generation takes longer per region (roughly 2x for two regions, 3x for three). VRAM usage barely changes
- Where regions physically touch in the image (e.g. two heads pressed together), features can still touch

## Common misconceptions

- **Without this extension (or with it off), a LoRA tag applies to the whole image no matter which line it is written on.** Forge Couple splits the prompt text per region, but it does not split LoRAs. This extension is what changes "the whole image" into "only the region whose line the tag is written on".
- **If you use a background line in Basic mode (First Line / Last Line):** tags written on that line are treated as common and apply everywhere. Write per-region LoRAs on the region lines, not on the background line.

## Tested with

Forge Neo `neo` 5998fb39ea347dfe3a72a8ec88a971e909ed8738 / Forge Couple c7884e81623d7fcbf4c92e3aea14ced8b5b6aa74

## License

MIT License. See the `LICENSE` file in this repository.
