"""Optional H3 LoRA stack. Disabled means an exact model/CLIP pass-through."""
import json
import math


def defaults():
    return {"enabled": False, "loras": [dict(enabled=False, name="", model=1.0, clip=1.0) for _ in range(10)]}


def active_slots(raw):
    d = json.loads(raw)
    if not isinstance(d, dict):
        raise ValueError("BART H3 LoRA: invalid settings")
    if not d.get("enabled", False):
        return []
    slots = d.get("loras", [])
    if not isinstance(slots, list) or len(slots) > 10:
        raise ValueError("BART H3 LoRA: expected up to 10 slots")
    out = []
    for i, slot in enumerate(slots, 1):
        if not isinstance(slot, dict):
            raise ValueError(f"BART H3 LoRA: invalid slot {i}")
        if not slot.get("enabled", False):
            continue
        name = slot.get("name", "")
        if not isinstance(name, str) or not name or name == "None":
            raise ValueError(f"BART H3 LoRA: slot {i} is enabled but has no file")
        try:
            sm, sc = float(slot.get("model", 1)), float(slot.get("clip", 1))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"BART H3 LoRA: invalid strength in slot {i}") from exc
        if not all(math.isfinite(x) and -20 <= x <= 20 for x in (sm, sc)):
            raise ValueError(f"BART H3 LoRA: strength out of range in slot {i}")
        if sm or sc:
            out.append((i, name, sm, sc))
    return out


class BartH3LoraStack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "clip": ("CLIP",), "settings": ("STRING", {"default": json.dumps(defaults()), "multiline": False})}}

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "apply"
    CATEGORY = "BART/H3"

    def apply(self, model, clip, settings):
        slots = active_slots(settings)
        if not slots:
            return model, clip
        import folder_paths
        from nodes import LoraLoader
        available = set(folder_paths.get_filename_list("loras"))
        for i, name, _, _ in slots:
            if name not in available or not folder_paths.get_full_path("loras", name):
                raise FileNotFoundError(f"BART H3 LoRA: slot {i}: {name}")
        # Use the same native loader as ComfyUI's regular LoRA Loader, in slot order.
        for _, name, sm, sc in slots:
            model, clip = LoraLoader().load_lora(model, clip, name, sm, sc)
        return model, clip


NODE_CLASS_MAPPINGS = {"BartH3LoraStack": BartH3LoraStack}
NODE_DISPLAY_NAME_MAPPINGS = {"BartH3LoraStack": "H3 LoRA Stack 𝘽𝘼𝙍𝙏"}
