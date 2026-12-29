"""ComfyUI-BART unified custom nodes."""
from .nodes import live_monitor, live_preview, output_fps, video_export, reference_studio, krea_studio, upscale_studio, video_join, h3_lora
from .modules import director, prompt_studio, color_match, quality_master

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _module in (live_monitor, live_preview, output_fps, video_export, reference_studio, krea_studio, upscale_studio, video_join, h3_lora, director, prompt_studio, color_match, quality_master):
    _duplicates = NODE_CLASS_MAPPINGS.keys() & _module.NODE_CLASS_MAPPINGS.keys()
    if _duplicates:
        raise RuntimeError(f"BART duplicate node IDs: {_duplicates}")
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

from .nodes import h3_temporal_stabilizer
NODE_CLASS_MAPPINGS.update(h3_temporal_stabilizer.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_temporal_stabilizer.NODE_DISPLAY_NAME_MAPPINGS)

from .nodes import h3_vae_diagnostic
NODE_CLASS_MAPPINGS.update(h3_vae_diagnostic.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_vae_diagnostic.NODE_DISPLAY_NAME_MAPPINGS)

from .nodes import h3_temporal_stabilizer_v2
NODE_CLASS_MAPPINGS.update(h3_temporal_stabilizer_v2.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_temporal_stabilizer_v2.NODE_DISPLAY_NAME_MAPPINGS)

from .nodes import h3_latent_imprint
NODE_CLASS_MAPPINGS.update(h3_latent_imprint.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_latent_imprint.NODE_DISPLAY_NAME_MAPPINGS)

from .nodes import h3_adaptive_latent_sampling
NODE_CLASS_MAPPINGS.update(h3_adaptive_latent_sampling.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_adaptive_latent_sampling.NODE_DISPLAY_NAME_MAPPINGS)

from .nodes import h3_adaptive_guider_fix32
NODE_CLASS_MAPPINGS.update(h3_adaptive_guider_fix32.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_adaptive_guider_fix32.NODE_DISPLAY_NAME_MAPPINGS)

from .nodes import h3_adaptive_guider_fix33
NODE_CLASS_MAPPINGS.update(h3_adaptive_guider_fix33.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_adaptive_guider_fix33.NODE_DISPLAY_NAME_MAPPINGS)

from .nodes import h3_adaptive_guider_fix34
NODE_CLASS_MAPPINGS.update(h3_adaptive_guider_fix34.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(h3_adaptive_guider_fix34.NODE_DISPLAY_NAME_MAPPINGS)


# BART Spiral: register the two existing BART Spiral nodes in this ONE node pack.
from . import spiral_probe
_spiral_duplicates=NODE_CLASS_MAPPINGS.keys() & spiral_probe.NODE_CLASS_MAPPINGS.keys()
if _spiral_duplicates: raise RuntimeError(f'BART Spiral: duplicate node IDs {_spiral_duplicates}')
NODE_CLASS_MAPPINGS.update(spiral_probe.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(spiral_probe.NODE_DISPLAY_NAME_MAPPINGS)

from . import native_cinema
_duplicates = NODE_CLASS_MAPPINGS.keys() & native_cinema.NODE_CLASS_MAPPINGS.keys()
if _duplicates: raise RuntimeError(f"BART duplicate native IDs: {_duplicates}")
NODE_CLASS_MAPPINGS.update(native_cinema.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(native_cinema.NODE_DISPLAY_NAME_MAPPINGS)

# BART GPU Test A: passive probe (no modifications to latent).
from . import bart_passive_probe_a as _bart_probe_a
_bart_probe_dup = NODE_CLASS_MAPPINGS.keys() & _bart_probe_a.NODE_CLASS_MAPPINGS.keys()
if _bart_probe_dup: raise RuntimeError(f'BART Test A: duplicate node IDs {_bart_probe_dup}')
NODE_CLASS_MAPPINGS.update(_bart_probe_a.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_probe_a.NODE_DISPLAY_NAME_MAPPINGS)

# BART_AI_BRIDGE_LAB_V01_BEGIN
from . import bart_ai_bridges as _bart_ai_lab_v01
_bart_ai_dups = NODE_CLASS_MAPPINGS.keys() & _bart_ai_lab_v01.NODE_CLASS_MAPPINGS.keys()
if _bart_ai_dups: raise RuntimeError(f'BART AI lab: duplicate node IDs {_bart_ai_dups}')
NODE_CLASS_MAPPINGS.update(_bart_ai_lab_v01.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_ai_lab_v01.NODE_DISPLAY_NAME_MAPPINGS)
# BART_AI_BRIDGE_LAB_V01_END

from .engine_lab import register_routes as _register_engine_lab
_register_engine_lab()

from .nodes import bart_fast_vae
_fast_vae_dup = NODE_CLASS_MAPPINGS.keys() & bart_fast_vae.NODE_CLASS_MAPPINGS.keys()
if _fast_vae_dup: raise RuntimeError(f"BART Fast VAE: duplicate node IDs {_fast_vae_dup}")
NODE_CLASS_MAPPINGS.update(bart_fast_vae.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(bart_fast_vae.NODE_DISPLAY_NAME_MAPPINGS)
