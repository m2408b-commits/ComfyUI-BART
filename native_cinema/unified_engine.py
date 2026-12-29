"""R16: unified BART sampler with resolution-adaptive local L05 dose."""
import logging
import math
from .l05_real import RealL05
import torch
from .engine_studio import view_video
from . import capture_r21, temporal_r64
from .genesis_l05 import L05Session, BartL05Attach, BartL05Verify

def resolution_gain(width=0,height=0):
    """Piecewise-linear pixel-area policy; 0 indicates old callers (baseline).
    Orientation is irrelevant; no boost for Full HD or larger.
    """
    if width<=0 or height<=0:return 1.0
    area=width*height
    points=((960*544,1.50),(1280*720,1.35),(1344*768,1.30),
            (1600*900,1.15),(1920*1080,1.0))
    if area<=points[0][0]:return points[0][1]
    for (a,ga),(b,gb) in zip(points,points[1:]):
        if area<=b:return ga+(gb-ga)*(area-a)/(b-a)
    return 1.0

class UnifiedSession(L05Session):
    def __init__(self,director_owner,refiner_owner,clip_index,cap,threshold,steps,live=False,width=0,height=0,microlaser=False,sampler_name=''):
        _sname=str(sampler_name or '').strip().lower()
        _is_turbo=int(steps)<=10
        _is_stochastic=any(t in _sname for t in ('lcm','sde','ancestral','euler_a'))
        _eff_cap=float(cap)
        _eff_thr=float(threshold)
        if _is_stochastic:
            _eff_cap=round(_eff_cap*0.50,4)
            _eff_thr=round(_eff_thr*1.15,3)
        elif _is_turbo:
            _eff_cap=round(_eff_cap*0.75,4)
        super().__init__(refiner_owner,clip_index,_eff_cap,_eff_thr,steps,live)
        self.director_owner=str(director_owner or '')
        self.sampler_name=_sname;self.is_turbo=_is_turbo;self.is_stochastic=_is_stochastic
        self.width=width;self.height=height;self._capture=None;self._r32_trial=None;self._r33_bridge=None;self._r64=None;self.microlaser=bool(microlaser)
        self.local_gain=resolution_gain(width,height)
        self.local_sensitivity=math.sqrt(min(self.local_gain,1.35));self.r64_seconds=0.0
    def _abort_capture(self):
        try:
            if self._capture is not None:self._capture.abort()
        except Exception as exc:logging.warning('[BART R21 CAPTURE cleanup] %s',exc)
    def make_controller(self):
        return RealL05(self.cap,self.threshold,steps=self.steps,
                       local_gain=self.local_gain,local_sensitivity=self.local_sensitivity,microlaser=self.microlaser,stochastic=self.is_stochastic)
    def engine_event(self,phase):
        if not self.director_owner:return
        try:
            from server import PromptServer
            instance=getattr(PromptServer,'instance',None)
            if instance is not None:
                instance.send_sync('bart_genesis_g06',dict(node_id=self.director_owner,clip_index=self.clip_index,phase=phase,calls=self.calls,applied=self.applied,mode='UNIFIED',rejected=self.rejected,peak=self.peak),instance.client_id)
        except Exception as exc:
            logging.warning('[BART UNIFIED telemetry] %s',exc)
    def outer(self,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=None):
        if self.active:raise RuntimeError('BART UNIFIED: concurrent sampler reuse')
        # A cancelled diagnostic must never leak to a future ordinary clip.
        temporal_r64.clear_anatomy_mask();self._r33_bridge=None;self._r64=temporal_r64.begin(self.clip_index,steps=self.steps,stochastic=self.is_stochastic)
        # L05 owns layout checks, controller construction, reset, callbacks and cleanup.
        self.calls=0;self.applied=0;self.rejected=0;self.peak=0.;self.completed=False;self.r64_seconds=0.0
        self.engine_event('running')
        # R32 is explicitly one-shot. No marker => unchanged R24 path.
        from pathlib import Path
        bridge_marker=Path(__file__).resolve().parents[1]/'BART_R33_BRIDGE.json'
        if bridge_marker.is_file():
            from .r33_trial.adapter import run_bridge
            return run_bridge(self,super().outer,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes,bridge_marker)
        marker=Path(__file__).resolve().parents[1]/'BART_R32_TRIAL.json'
        if marker.is_file():
            from .r32_trial.adapter import run_trial
            return run_trial(self,super().outer,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes,marker)
        if self.microlaser:print('[BART MICROLASER R22] ACTIVE experimental strict latent scan; no semantic ROI; bounded dose; baseline fallback',flush=True)
        print(f'[BART ENGINE UNIFIED R16] ACTIVE resolution={self.width}x{self.height} local_gain={self.local_gain:.3f} local_threshold={self.threshold/self.local_sensitivity:.3f} base_cap={self.cap:.3f} max_local_cap={min(.25,self.cap*self.local_gain):.3f} guard=turbo:{self.is_turbo}/stoch:{self.is_stochastic}({self.sampler_name or "auto"}); original noise',flush=True)
        try:
            # Marker must be explicitly placed in the node root by the user.
            try:
                self._capture=capture_r21.begin(dict(clip_index=self.clip_index,seed=str(seed),width=self.width,height=self.height,
                    cap=self.cap,threshold=self.threshold,steps=self.steps,latent_shapes=[list(s) for s in latent_shapes] if latent_shapes is not None else None))
            except Exception as exc:
                logging.warning('[BART R21 CAPTURE begin] %s',exc);self._capture=None
            result=super().outer(executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=latent_shapes)
            if self._capture is not None:
                try:
                    final=None
                    try:
                        v,_=view_video(result,latent_shapes)
                        final=v.detach().to(device='cpu',dtype=torch.float32).contiguous().numpy()
                    except Exception:pass # raw history remains useful; metadata marks absence
                    self._capture.finish(final)
                except Exception as exc:
                    logging.warning('[BART R21 CAPTURE finish] %s',exc)
                    self._abort_capture()
                finally:self._capture=None
            return result
        except Exception:
            self.engine_event('error')
            raise
        finally:
            temporal_r64.clear_anatomy_mask()
            self._r64=None
            if self._capture is not None:
                self._abort_capture();self._capture=None
    @torch.no_grad()
    def post(self,args):
        if not self.active:raise RuntimeError('BART UNIFIED: callback outside sampling')
        if self._r32_trial is not None:
            from .r32_trial.adapter import trial_post
            return trial_post(self,args)
        # RealL05 already checks finite values in its CPU scan. Only the cap-zero
        # bypass needs the original LIGHT finite check; no second scan at normal cap.
        if self.cap<=0:
            video,_=view_video(args['denoised'],self.shapes)
            if not bool(torch.isfinite(video).all()):raise RuntimeError('BART UNIFIED: nonfinite input')
        result=super().post(args)
        if self._r64 is not None:
            import time as _t_r64
            _r64_t0=_t_r64.perf_counter()
            result=self._r64.step(result,self.shapes,self.calls,getattr(self.controller,'last_sigma',None),l05_rms=getattr(self.controller,'last_actual_rms',0.0))
            self.r64_seconds+=_t_r64.perf_counter()-_r64_t0
        if self._capture is not None:
            try:
                # The R16 controller already copied the untouched prediction
                # from GPU to CPU, so reuse that immutable raw history entry.
                self._capture.add(self.controller.history[-1],self.controller.last_sigma)
            except Exception as exc:
                logging.warning('[BART R21 CAPTURE callback] %s',exc)
                self._abort_capture();self._capture=None
        try:
            if torch.cuda.is_available():
                _free_b, _ = torch.cuda.mem_get_info()
                if _free_b < 1_200_000_000:
                    torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            import time as _t_yield
            _t_yield.sleep(0.005)
        except Exception:
            pass
        return result

class BartUnifiedAttach:
    @classmethod
    def INPUT_TYPES(cls):
        d=BartL05Attach.INPUT_TYPES()
        d['required']['refiner_owner']=d['required'].pop('owner')
        d['required']['director_owner']=('STRING',{'default':''})
        d['optional'].update(width=('INT',{'default':0,'min':0,'max':16384}),height=('INT',{'default':0,'min':0,'max':16384}),microlaser=('BOOLEAN',{'default':False}),sampler_name=('STRING',{'default':''}))
        return d
    RETURN_TYPES=('MODEL','BART_UNIFIED_WITNESS')
    FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,model,director_owner,refiner_owner,clip_index,cap,threshold,steps,live=False,width=0,height=0,microlaser=False,sampler_name=''):
        import comfy.patcher_extension as pe
        if any(model.model_options.get(k) for k in ('sampler_post_cfg_function','sampler_cfg_function','sampler_pre_cfg_function')):
            raise RuntimeError('BART UNIFIED: conflicting guidance hook')
        patched=model.clone()
        session=UnifiedSession(director_owner,refiner_owner,clip_index,cap,threshold,steps,live,width,height,microlaser,sampler_name=sampler_name)
        patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,'bart_engine_unified',session.outer)
        patched.set_model_sampler_post_cfg_function(session.post,disable_cfg1_optimization=False)
        return patched,session

class BartUnifiedVerify:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'witness':('BART_UNIFIED_WITNESS',)},'optional':{'vae':('VAE',)}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,witness,vae=None):
        try:
            result=BartL05Verify().run(latent,witness)
        except Exception:
            witness.engine_event('error')
            raise
        _l05_s=float(getattr(witness,'engine_seconds',0.0))
        _r64_s=float(getattr(witness,'r64_seconds',0.0))
        print(f'[BART ENGINE UNIFIED] VERIFIED calls={witness.calls} applied={witness.applied} rejected={witness.rejected} peak_global_RMS={witness.peak:.6f} l05_wall_s={_l05_s:.3f} r64_wall_s={_r64_s:.3f} total_correction_s={_l05_s+_r64_s:.3f}',flush=True)
        witness.engine_event('verified')
        if witness._r33_bridge is not None:
            from .r33_trial.adapter import verify_bridge
            verify_bridge(latent,witness,vae)
        return result
