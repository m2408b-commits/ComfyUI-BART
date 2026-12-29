"""Internal normal-generation node, only routed by the existing motor switch."""
import json, time

class BartR60CadenceCorrection:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'images':('IMAGE',),'vae':('VAE',),'project':('STRING',),'clip_index':('INT',)}}
    RETURN_TYPES=('LATENT','IMAGE');FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,images,vae,project,clip_index):
        try:
            from ..temporal_r64 import is_r63_enabled
            if not is_r63_enabled():
                print(f'[BART R63] BYPASSED (r63_enabled=False) / clip {clip_index} — original kept in 0.000s',flush=True)
                return (latent,images)
        except Exception:
            pass
        start=time.perf_counter();print(f'[BART R63] Automatic correction ON / clip {clip_index}',flush=True)
        # Heavy scientific imports are lazy, preserving normal BART startup.
        try:
            from .replay_cadence import replay
        except ImportError as exc:
            print(f'[BART R63] CORRECTION_UNAVAILABLE: {exc}; original kept',flush=True);return (latent,images)
        result,report=replay(latent,images,vae,enabled=True)
        report.update(clip_index=int(clip_index),seconds=round(time.perf_counter()-start,3))
        print('[BART R63] '+json.dumps(report,ensure_ascii=True,default=str),flush=True)
        if report.get('applied') is not True:print('[BART R63] ORIGINAL KEPT',flush=True)
        else:print('[BART R63] CORRECTION APPLIED',flush=True)
        return result
