"""Change export cadence only; preserve audio, native H3 timing and other branches."""
from fractions import Fraction
import torch

RATES = (12, 15, 16, 18, 20, 23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60)

def target_rate(value):
    n = float(value)
    if n not in RATES:
        raise ValueError("BART: unsupported output FPS")
    return {23.976: Fraction(24000, 1001), 29.97: Fraction(30000, 1001), 59.94: Fraction(60000, 1001)}.get(n, Fraction(str(n)))

def frame_indices(count, source, target):
    if count < 1 or source <= 0 or target <= 0:
        raise ValueError("BART: invalid video duration")
    out_count = max(1, round(count * target / source))
    # Sample at each output frame's midpoint; nearest source frame, no interpolation.
    return [min(count - 1, int((Fraction(i, 1) + Fraction(1, 2)) * source / target)) for i in range(out_count)]

class BartH3OutputFPS:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "fps": ("FLOAT", {"default": 24.0, "min": 12.0, "max": 60.0, "step": 0.001})}}
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("VIDEO",)
    FUNCTION = "retime"
    CATEGORY = "BART/Video"
    DESCRIPTION = "Export cadence only: duplicates/drops frames, retains audio and native H3 timeline. 24 FPS is an exact bypass for native video."
    def retime(self, video, fps):
        target = target_rate(fps)
        components = video.get_components()
        source = Fraction(components.frame_rate).limit_denominator(100000)
        if source == target:
            return (video,)
        images = components.images
        indices = torch.tensor(frame_indices(len(images), source, target), dtype=torch.long, device=images.device)
        frames = images.index_select(0, indices)
        from comfy_api.latest import InputImpl, Types
        # Keep the existing bit depth; preserve additional metadata where exposed by the API.
        from dataclasses import is_dataclass, replace
        if is_dataclass(components):
            result = replace(components, images=frames, frame_rate=target)
        else:
            result = Types.VideoComponents(images=frames, audio=components.audio, frame_rate=target)
        return (InputImpl.VideoFromComponents(result, bit_depth=video.get_bit_depth()),)

NODE_CLASS_MAPPINGS = {"BartH3OutputFPS": BartH3OutputFPS}
NODE_DISPLAY_NAME_MAPPINGS = {"BartH3OutputFPS": "BART • Výstupní FPS"}
