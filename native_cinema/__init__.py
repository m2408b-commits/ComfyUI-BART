from .engine import BartNativeCinemaStudioV3,BartV3ReadMemory,BartV3StageClip,BartV3CinemaOutput
NODE_CLASS_MAPPINGS={c.__name__:c for c in (BartNativeCinemaStudioV3,BartV3ReadMemory,BartV3StageClip,BartV3CinemaOutput)}
NODE_DISPLAY_NAME_MAPPINGS={'BartNativeCinemaStudioV3':'Native Cinema Studio 𝘽𝘼𝙍𝙏','BartV3CinemaOutput':'Cinema Output 𝘽𝘼𝙍𝙏','BartV3ReadMemory':'Native Memory Reader 𝘽𝘼𝙍𝙏','BartV3StageClip':'Native Candidate Store 𝘽𝘼𝙍𝙏'}
WEB_DIRECTORY='./web'
from .integrated import BartNativeCinemaIntegratedV3,BartV3IntegratedMemory,BartV3VideoFromPath,BartExactOpeningFrame,BartLastOpeningFrame,BartH3MotionTimestepGate,BartColorAnchor
NODE_CLASS_MAPPINGS['BartExactOpeningFrame']=BartExactOpeningFrame
NODE_CLASS_MAPPINGS['BartLastOpeningFrame']=BartLastOpeningFrame
NODE_CLASS_MAPPINGS['BartH3MotionTimestepGate']=BartH3MotionTimestepGate
NODE_CLASS_MAPPINGS['BartColorAnchor']=BartColorAnchor
from .h3_math_accel import BartH3MathAccelerator
NODE_CLASS_MAPPINGS['BartH3MathAccelerator']=BartH3MathAccelerator
NODE_DISPLAY_NAME_MAPPINGS['BartH3MathAccelerator']='BART H3 Math Accelerator'
for cls,label in [(BartNativeCinemaIntegratedV3,'Native Cinema Director V3 𝘽𝘼𝙍𝙏'),(BartV3IntegratedMemory,'Native Reference Memory 𝘽𝘼𝙍𝙏'),(BartV3VideoFromPath,'Native Video Link 𝘽𝘼𝙍𝙏')]:
    NODE_CLASS_MAPPINGS[cls.__name__]=cls
    NODE_DISPLAY_NAME_MAPPINGS[cls.__name__]=label

from .studio31 import BartV31LivePreviewSettings,BartV31PreviewAttach,BartV31RefinerSettings,BartV31MaskMonitor,BartV31RefinerPhase
for cls,label in [(BartV31LivePreviewSettings,"Live Video Preview 𝘽𝘼𝙍𝙏"),(BartV31PreviewAttach,"Native Preview Adapter 𝘽𝘼𝙍𝙏"),(BartV31RefinerSettings,"H3 Refiner Studio 𝘽𝘼𝙍𝙏"),(BartV31MaskMonitor,"Native Mask Monitor 𝘽𝘼𝙍𝙏"),(BartV31RefinerPhase,"Native Refiner Phase 𝘽𝘼𝙍𝙏")]:
    NODE_CLASS_MAPPINGS[cls.__name__]=cls
    NODE_DISPLAY_NAME_MAPPINGS[cls.__name__]=label

from .studio31 import BartV31EnhancementsPanel
NODE_CLASS_MAPPINGS['BartV31EnhancementsPanel']=BartV31EnhancementsPanel
NODE_DISPLAY_NAME_MAPPINGS['BartV31EnhancementsPanel']='Cinema Enhancements 𝘽𝘼𝙍𝙏'

from .progress import BartCinemaProgress
NODE_CLASS_MAPPINGS["BartCinemaProgress"]=BartCinemaProgress
NODE_DISPLAY_NAME_MAPPINGS["BartCinemaProgress"]="Cinema Progress 𝘽𝘼𝙍𝙏"

from .playback import BartCinemaPlayback, register as register_playback
NODE_CLASS_MAPPINGS['BartCinemaPlayback']=BartCinemaPlayback
NODE_DISPLAY_NAME_MAPPINGS['BartCinemaPlayback']='Cinema Playback 𝘽𝘼𝙍𝙏'
try:
    import server
except ImportError: pass
else:
    if getattr(server.PromptServer,"instance",None) is not None: register_playback()

# Optional CPU-first, persistent character memory; never alters Temporal Anchor.
from .character_memory import BartCharacterMemoryGallery, BartV3CharacterReference, register as register_characters
for cls,label in [(BartCharacterMemoryGallery,'Character Memory 𝘽𝘼𝙍𝙏'),(BartV3CharacterReference,'Character Reference Loader 𝘽𝘼𝙍𝙏')]:
    NODE_CLASS_MAPPINGS[cls.__name__]=cls
    NODE_DISPLAY_NAME_MAPPINGS[cls.__name__]=label
try:
    import server
except ImportError: pass
else:
    if getattr(server.PromptServer,'instance',None) is not None: register_characters()

from .latent_temporal_mask import BartV31LatentTemporalMask
from .studio31 import BartV31PreserveAudio
NODE_CLASS_MAPPINGS['BartV31LatentTemporalMask']=BartV31LatentTemporalMask
NODE_CLASS_MAPPINGS['BartV31PreserveAudio']=BartV31PreserveAudio
NODE_DISPLAY_NAME_MAPPINGS['BartV31LatentTemporalMask']='Latent Temporal Mask 𝘽𝘼𝙍𝙏'
NODE_DISPLAY_NAME_MAPPINGS['BartV31PreserveAudio']='Preserve Audio 𝘽𝘼𝙍𝙏'

# Internal passive telemetry nodes; no frontend changes.
from .blackbox_v37 import BartV37BlackBoxAttach, BartV37BlackBoxLatent, BartV37BlackBoxImages
for _cls in (BartV37BlackBoxAttach, BartV37BlackBoxLatent, BartV37BlackBoxImages):
    if _cls.__name__ in NODE_CLASS_MAPPINGS: raise RuntimeError('BART Black Box duplicate')
    NODE_CLASS_MAPPINGS[_cls.__name__]=_cls
    NODE_DISPLAY_NAME_MAPPINGS[_cls.__name__]=_cls.__name__

from .engine_studio import BartStudioAttach, BartStudioVerify
for _cls in (BartStudioAttach,BartStudioVerify):
    NODE_CLASS_MAPPINGS[_cls.__name__]=_cls
    NODE_DISPLAY_NAME_MAPPINGS[_cls.__name__]=_cls.__name__

from .latent_continuity import BartLatentContinuity
NODE_CLASS_MAPPINGS["BartLatentContinuity"]=BartLatentContinuity
NODE_DISPLAY_NAME_MAPPINGS["BartLatentContinuity"]="Adaptive Latent Continuity BART"

from .studio31 import BartV31MaskWitness
NODE_CLASS_MAPPINGS['BartV31MaskWitness']=BartV31MaskWitness
NODE_DISPLAY_NAME_MAPPINGS['BartV31MaskWitness']='SAM Mask Witness BART'

from .genesis_l05 import BartL05Attach, BartL05Verify
for _cls in (BartL05Attach, BartL05Verify):
    NODE_CLASS_MAPPINGS[_cls.__name__]=_cls
    NODE_DISPLAY_NAME_MAPPINGS[_cls.__name__]=_cls.__name__

from .combined_lab import BartCombinedAttach
NODE_CLASS_MAPPINGS["BartCombinedAttach"]=BartCombinedAttach
NODE_DISPLAY_NAME_MAPPINGS["BartCombinedAttach"]="BART Combined LAB"

from .engine_studio import BartLightAttach
NODE_CLASS_MAPPINGS["BartLightAttach"]=BartLightAttach
NODE_DISPLAY_NAME_MAPPINGS["BartLightAttach"]="BART Engine LIGHT"

# R15 single production-candidate motor path; old internal nodes remain for legacy tests.
from .unified_engine import BartUnifiedAttach, BartUnifiedVerify
for _cls in (BartUnifiedAttach, BartUnifiedVerify):
    NODE_CLASS_MAPPINGS[_cls.__name__]=_cls
    NODE_DISPLAY_NAME_MAPPINGS[_cls.__name__]=_cls.__name__

# BART R37/R38 diagnostic mappings
from .r37_reference_audit import NODE_CLASS_MAPPINGS as _R37_CLASSES
NODE_CLASS_MAPPINGS.update(_R37_CLASSES)

# Experimental R43 remains inactive without one-shot marker and Director engine ON.
from .r43_gpu.adapter import BartR43Attach, BartR43Verify
for _cls in (BartR43Attach,BartR43Verify):
    NODE_CLASS_MAPPINGS[_cls.__name__]=_cls

from .r51_feedback.adapter import BartR51Feedback
NODE_CLASS_MAPPINGS['BartR51Feedback']=BartR51Feedback
NODE_DISPLAY_NAME_MAPPINGS['BartR51Feedback']='BART R51 Native Feedback'

# R60: existing H3 Director motor's automatic cadence correction.
from .cadence_correction.adapter import BartR60CadenceCorrection
NODE_CLASS_MAPPINGS['BartR60CadenceCorrection']=BartR60CadenceCorrection
NODE_DISPLAY_NAME_MAPPINGS['BartR60CadenceCorrection']='BART Cadence Correction'

from .integrated import BartR55IntegratedMemory
NODE_CLASS_MAPPINGS['BartR55IntegratedMemory']=BartR55IntegratedMemory
NODE_DISPLAY_NAME_MAPPINGS['BartR55IntegratedMemory']='BART Motion Reference Memory'

from .output_cleanup import register as register_output_cleanup
try:
    import server
except ImportError: pass
else:
    if getattr(server.PromptServer,"instance",None) is not None:
        register_output_cleanup()
        from .v5_settings import register_routes as _reg_v5_settings
        _reg_v5_settings()
