import logging
import time
import torch
from .engine import grade, MODES
from comfy.utils import ProgressBar
import comfy.model_management as mm
from server import PromptServer

class BartAdaptiveVideoColorMatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'image_ref': ('IMAGE',), 'image_target': ('IMAGE',),
            'enabled': ('BOOLEAN', {'default': True}),
            'mode': (list(MODES), {'default':'Adaptive Cinema'}),
            'strength': ('FLOAT', {'default':.35,'min':0.,'max':1.,'step':.01}),
            'temporal_stability': ('FLOAT', {'default':.85,'min':0.,'max':1.,'step':.01}),
            'scene_sensitivity': ('FLOAT', {'default':.75,'min':0.,'max':1.,'step':.01}),
            'preserve_lighting': ('BOOLEAN', {'default':True}),
            'anti_flicker': ('BOOLEAN', {'default':True}),
            'scene_guard': ('BOOLEAN', {'default':True}),
            'optimize_memory': ('BOOLEAN', {'default':False}),
            'chunk_size': ('INT', {'default':4,'min':1,'max':32}),
            'fallback_on_error': ('BOOLEAN', {'default':True}),
        }, 'hidden': {'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('IMAGE',); RETURN_NAMES=('image',); FUNCTION='run'; CATEGORY='BART/Video'
    def run(self,image_ref,image_target,enabled=True,mode='Adaptive Cinema',strength=.35,temporal_stability=.85,scene_sensitivity=.75,preserve_lighting=True,anti_flicker=True,scene_guard=True,optimize_memory=False,chunk_size=4,fallback_on_error=True,unique_id=None):
        n=len(image_target); p=ProgressBar(max(1,2*n)); last=0.
        def report(phase,done,total,protected,cuts,message):
            nonlocal last
            if phase in ('analysis','grade') and done<total and time.monotonic()-last<.15: return
            last=time.monotonic()
            value=done if phase=='analysis' else n+done if phase=='grade' else 2*n if phase in ('done','bypass','fallback') else 0
            try: p.update_absolute(value,max(1,2*n))
            except Exception: pass
            try:
                server=PromptServer.instance
                server.send_sync('bart.color_match.progress',{'node':str(unique_id),'phase':phase,'done':done,'total':total,'protected':protected,'cuts':cuts,'message':message},server.client_id)
            except Exception: pass
        if not enabled:
            report('bypass',n,n,0.,0,'Vypnuto – originál'); return (image_target,)
        report('start',0,n,0.,0,'Spouštím')
        try:
            result=grade(image_ref,image_target,mode=mode,strength=strength,temporal=temporal_stability,sensitivity=scene_sensitivity,preserve_lighting=preserve_lighting,anti_flicker=anti_flicker,scene_guard=scene_guard,optimize_memory=optimize_memory,chunk_size=chunk_size,progress=report,cancel=mm.throw_exception_if_processing_interrupted)
        except (ValueError,torch.cuda.OutOfMemoryError) as e:
            if not fallback_on_error: raise
            logging.warning('[BART Color Match] Original passed through: %s',e)
            report('fallback',n,n,0.,0,'Varování – originál bez korekce'); result=image_target
        return (result,)
NODE_CLASS_MAPPINGS={'BartAdaptiveVideoColorMatch':BartAdaptiveVideoColorMatch}
NODE_DISPLAY_NAME_MAPPINGS={'BartAdaptiveVideoColorMatch':'Adaptive Video Color Match 𝘽𝘼𝙍𝙏'}
WEB_DIRECTORY='./web'
