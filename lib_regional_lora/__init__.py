"""sd-forge-regional-lora: per-region LoRA for Forge Couple on Forge Neo (Anima)."""

LOG_PREFIX = "[Regional LoRA]"


def log(msg: str, *, level: str = "INFO") -> None:
    print(f"{LOG_PREFIX} {level}: {msg}", flush=True)
