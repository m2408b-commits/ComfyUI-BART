"""Isolated AI bridge lab inside the existing unified ComfyUI-BART pack."""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
__all__=['NODE_CLASS_MAPPINGS','NODE_DISPLAY_NAME_MAPPINGS']

# BART_H3_REAL_AI_BRIDGE_V02_BEGIN
from . import h3_real_bridge_v02 as _bart_h3_real_v02
_dups = NODE_CLASS_MAPPINGS.keys() & _bart_h3_real_v02.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Real AI duplicate node IDs {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_h3_real_v02.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_h3_real_v02.NODE_DISPLAY_NAME_MAPPINGS)
# BART_H3_REAL_AI_BRIDGE_V02_END

# BART_REAL_VIDEO_V03_BEGIN
from . import real_video_source_v03 as _bart_real_video_v03
_dups = NODE_CLASS_MAPPINGS.keys() & _bart_real_video_v03.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Real Video duplicate IDs: {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_real_video_v03.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_real_video_v03.NODE_DISPLAY_NAME_MAPPINGS)
# BART_REAL_VIDEO_V03_END

# BART_H3_TEMPORAL_V04_BEGIN
from . import h3_temporal_bridge_v04 as _bart_h3_temporal_v04
_dups=NODE_CLASS_MAPPINGS.keys() & _bart_h3_temporal_v04.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Temporal V04 node ID collision: {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_h3_temporal_v04.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_h3_temporal_v04.NODE_DISPLAY_NAME_MAPPINGS)
# BART_H3_TEMPORAL_V04_END

# BART_H3_FAST_HYBRID_V05_BEGIN
from . import fast_hybrid_v05 as _bart_h3_fast_hybrid_v05
_dups=NODE_CLASS_MAPPINGS.keys() & _bart_h3_fast_hybrid_v05.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Fast Hybrid V05 node ID collision: {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_h3_fast_hybrid_v05.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_h3_fast_hybrid_v05.NODE_DISPLAY_NAME_MAPPINGS)
# BART_H3_FAST_HYBRID_V05_END

# BART_H3_FAST_DECISION_V06_BEGIN
from . import fast_decision_v06 as _bart_h3_fast_decision_v06
_dups=NODE_CLASS_MAPPINGS.keys() & _bart_h3_fast_decision_v06.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Fast Decision V06 node collision: {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_h3_fast_decision_v06.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_h3_fast_decision_v06.NODE_DISPLAY_NAME_MAPPINGS)
# BART_H3_FAST_DECISION_V06_END

# BART_H3_QUALITY_GATE_V07_BEGIN
from . import quality_gate_v07 as _bart_h3_quality_gate_v07
_dups=NODE_CLASS_MAPPINGS.keys() & _bart_h3_quality_gate_v07.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Quality Gate V07 node collision: {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_h3_quality_gate_v07.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_h3_quality_gate_v07.NODE_DISPLAY_NAME_MAPPINGS)
# BART_H3_QUALITY_GATE_V07_END

# BART_H3_REGION_QUALITY_V08_BEGIN
from . import region_quality_v08 as _bart_h3_region_quality_v08
_dups=NODE_CLASS_MAPPINGS.keys() & _bart_h3_region_quality_v08.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Region V08 node collision: {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_h3_region_quality_v08.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_h3_region_quality_v08.NODE_DISPLAY_NAME_MAPPINGS)
# BART_H3_REGION_QUALITY_V08_END

# BART_H3_TEMPORAL_TREND_V09_BEGIN
from . import comfy_nodes_v09 as _bart_h3_temporal_trend_v09
_dups=NODE_CLASS_MAPPINGS.keys() & _bart_h3_temporal_trend_v09.NODE_CLASS_MAPPINGS.keys()
if _dups: raise RuntimeError(f'BART Temporal V09 node collision: {_dups}')
NODE_CLASS_MAPPINGS.update(_bart_h3_temporal_trend_v09.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_bart_h3_temporal_trend_v09.NODE_DISPLAY_NAME_MAPPINGS)
# BART_H3_TEMPORAL_TREND_V09_END
