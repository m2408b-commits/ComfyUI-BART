"""Experimental coordinated LIGHT + L05, one outer wrapper and one post-CFG callback.
No changes to either correction algorithm. Not GPU-qualified."""
from .engine_studio import LightSession
from .genesis_l05 import L05Session

class CombinedSession:
    def __init__(self, director_owner, refiner_owner, clip_index, cap, threshold, steps, live=False):
        self.engine = LightSession(director_owner, clip_index)
        self.correction = L05Session(refiner_owner, clip_index, cap, threshold, steps, live)
    def outer(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        def inner(*args, **kwargs):
            return self.correction.outer(executor, *args, **kwargs)
        result = self.engine.outer(inner, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
        if self.engine.calls != self.correction.calls or not self.correction.completed:
            raise RuntimeError('BART combined: callback counts or completion differ')
        print(f'[BART COMBINED LAB] calls={self.engine.calls} LIGHT_applied={self.engine.applied} L05_applied={self.correction.applied}',flush=True)
        return result
    def post(self, args):
        # LIGHT passes the packed tensor unchanged. L05 owns the sole correction.
        first = self.engine.post(args)
        return self.correction.post(dict(args, denoised=first))

class BartCombinedAttach:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('MODEL',),'director_owner':('STRING',{'default':''}),'refiner_owner':('STRING',{'default':''}),'clip_index':('INT',{'default':1,'min':1,'max':30}),'cap':('FLOAT',{'default':.12,'min':0,'max':.25}),'threshold':('FLOAT',{'default':2.5,'min':1,'max':8}),'steps':('INT',{'default':12,'min':1}),'live':('BOOLEAN',{'default':False})}}
    RETURN_TYPES=('MODEL','BART_STUDIO_WITNESS','BART_L05_WITNESS'); FUNCTION='run'; CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw): return float('nan')
    def run(self,model,director_owner,refiner_owner,clip_index,cap,threshold,steps,live=False):
        import comfy.patcher_extension as pe
        if any(model.model_options.get(k) for k in ('sampler_post_cfg_function','sampler_cfg_function','sampler_pre_cfg_function')):
            raise RuntimeError('BART combined: unexpected guidance hook; do not overwrite')
        patched=model.clone(); session=CombinedSession(director_owner,refiner_owner,clip_index,cap,threshold,steps,live)
        patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,'bart_combined_lab',session.outer)
        patched.set_model_sampler_post_cfg_function(session.post,disable_cfg1_optimization=False)
        return patched,session.engine,session.correction
