"""One-shot GPU experiment, normal H3 sampler, CPU R43 at public pre-VAE latent.
No production claims. No audio mutation, no extra model inference, no GPU history."""
from pathlib import Path
import hashlib, json, os, time, uuid
import numpy as np
import torch
from ..engine_studio import view_video

MARKER='BART_R43_GPU_TEST.json'
OTHER=('BART_R37_REF_TEST.json','BART_CAPTURE_R21_ONCE.txt','BART_R32_TRIAL.json','BART_R33_BRIDGE.json')
ROOT=Path(__file__).resolve().parents[2]

def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read_marker(root=ROOT):
    p=root/MARKER
    if not p.is_file():return None
    if any((root/k).exists() for k in OTHER):raise RuntimeError('BART R43: disarm other diagnostic markers first')
    cfg=json.loads(p.read_text(encoding='utf-8-sig'))
    if set(cfg)!= {'mode'} or cfg['mode'] not in ('baseline','natural'):raise ValueError('BART R43: invalid test mode')
    return cfg

class Session:
    def __init__(self,mode,manifest,root=ROOT):
        self.mode=mode;self.manifest=manifest;self.root=root
        self.active=False;self.recording=False;self.history=[];self.sigmas=[];self.shapes=None
        self.calls=0;self.error=None;self.dest=None;self.completed=False;self.internal=None
    def outer(self,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=None):
        if self.active:raise RuntimeError('BART R43: concurrent session')
        import folder_paths
        from ..r32_trial.adapter import video_cpu,write_json
        self.history=[];self.sigmas=[];self.calls=0;self.error=None;self.completed=False;self.dest=None;self.internal=None
        self.active=True;self.recording=False;self.shapes=latent_shapes;self.started=time.perf_counter()
        try:
            # Atomically claim a single sampler invocation. No second clip is corrected.
            actual=read_marker(self.root)
            if actual!= {'mode':self.mode}:raise RuntimeError('BART R43: marker consumed or changed; re-arm only for manual clip 1')
            run=uuid.uuid4().hex[:12];p=self.root/MARKER
            os.replace(p,self.root/f'BART_R43_GPU_TEST.used-{run}.json')
            self.dest=Path(folder_paths.get_output_directory())/'BART_R43_GPU_TEST'/run
            self.dest.mkdir(parents=True,exist_ok=False)
            self.manifest=dict(self.manifest,seed=str(seed),mode=self.mode,run_id=run,
                               torch=str(torch.__version__),cuda_available=bool(torch.cuda.is_available()))
            if torch.cuda.is_available():self.manifest['gpu']=str(torch.cuda.get_device_name())
            try:
                v,_=view_video(noise,latent_shapes)
                view_video(latent_image,latent_shapes)
                if denoise_mask is not None:raise ValueError('masked sampling unsupported')
                if tuple(v.shape[:2])!=(1,24) or tuple(v.shape[-2:])!=(36,60) or not 32<=v.shape[2]<=52:
                    raise ValueError(f'R43 supported trial shape range [1,24,32..52,36,60], got {tuple(v.shape)}')
                self.recording=True
            except Exception as exc:self.error=f'preflight: {exc}'
            print(f'[BART R43 GPU] {self.mode.upper()} seed={seed}; native sampling; R43 only after sampler; capture={self.recording}',flush=True)
            result=executor(noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=latent_shapes)
            if self.error is None:
                try:
                    v,_=view_video(result,latent_shapes);self.internal=video_cpu(v)
                    if not np.isfinite(self.internal).all():raise ValueError('nonfinite final internal')
                except Exception as exc:self.error=f'final internal: {exc}'
            self.completed=True
            try:write_json(self.dest/'R43_REPORT.json',dict(status='AWAITING_FINAL_LATENT',**self.manifest,calls=self.calls,error=self.error))
            except Exception as exc:self.error=f'report write: {exc}'
            return result
        except BaseException:
            self.history.clear();self.internal=None
            raise
        finally:
            self.active=False;self.recording=False
    @torch.no_grad()
    def post(self,args):
        x=args['denoised']
        if not self.active:return x
        self.calls+=1
        if not self.recording:return x
        try:
            from ..r32_trial.adapter import video_cpu
            if self.calls>8:raise ValueError('expected exactly 8 raw predictions')
            v,_=view_video(x,self.shapes)
            raw=video_cpu(v)
            if not np.isfinite(raw).all():raise ValueError('nonfinite raw')
            sig=args.get('sigma',args.get('timestep'))
            if isinstance(sig,torch.Tensor):sig=float(sig.flatten()[0]) if sig.numel() else None
            if sig is None or not np.isfinite(float(sig)):raise ValueError('invalid sigma')
            sig=float(sig)
            if self.sigmas and sig>=self.sigmas[-1]:raise ValueError('raw sigmas not strictly descending')
            self.history.append(raw);self.sigmas.append(sig)
            print(f'[BART R43 GPU] capture {self.calls}/8 sigma={sig:.6f}',flush=True)
        except Exception as exc:
            self.error=f'capture: {exc}';self.recording=False;self.history.clear()
        return x

@torch.no_grad()
def verify(latent,session):
    """Fail closed: only valid, bounded final candidate replaces video component."""
    if not session.completed or session.dest is None:return latent
    from ..r32_trial.adapter import video_cpu,write_json
    from ..r33_trial.adapter import _public_video,_with_video
    from ..r33_trial.core import affine_bridge
    t=time.perf_counter();report=dict(session.manifest,status='REJECTED',calls=session.calls,sigmas=session.sigmas,
        natural_ground_truth_available=False,production_approved=False,applied=False,changed_cells=0)
    result=latent;history=session.history
    try:
        if session.error:raise ValueError(session.error)
        if session.calls!=8 or len(history)!=8:raise ValueError('expected eight complete raw predictions')
        v,layout=_public_video(latent,session.shapes);base=video_cpu(v);internal=session.internal
        if not np.isfinite(base).all() or any(a.shape!=base.shape for a in history):raise ValueError('final layout/history invalid')
        if internal is None:raise ValueError('missing final internal latent')
        gain,offset,bridge=affine_bridge(internal,base)
        report.update(layout=layout,activation_dtype=str(v.dtype),base_sha256=digest(base),internal_sha256=digest(internal),raw_sha256=[digest(a) for a in history],bridge=bridge)
        report['history_cpu_mib']=sum(a.nbytes for a in history)/1024**2
        report['sampler_wall_s']=t-session.started
        # Always save actual native final and raw inputs for the next local experiment.
        # No prompt, image, audio, or GPU tensor retained.
        np.savez(session.dest/'R43_INPUTS.npz',final=internal,public_final=base,**{f'raw_{i+1:02d}':a for i,a in enumerate(history)})
        if session.mode=='baseline':
            report.update(status='BASELINE',final_sha256=digest(base))
        else:
            from .r43_axis_sector_combined import correct
            proposal,details=correct(history,internal,enabled=True,memory=False)
            report['algorithm']=details
            if not isinstance(proposal,np.ndarray) or proposal.shape!=internal.shape or proposal.dtype!=internal.dtype or not np.isfinite(proposal).all():raise ValueError('bad proposal')
            if digest(base)!=report['base_sha256'] or digest(internal)!=report['internal_sha256'] or [digest(a) for a in history]!=report['raw_sha256']:raise ValueError('algorithm mutated inputs')
            changed=np.any(proposal!=internal,axis=0)
            if changed.any() and not details.get('chosen'):raise ValueError('change without selected evidence')
            if not changed.any():
                report.update(status='NO_CANDIDATE',final_sha256=digest(base))
            else:
                # The frozen solver already applies local support and dose limits.
                # Independently reject opening/closing mutations and excessive spread.
                if changed[:3].any() or changed[-2:].any() or changed.mean()>.08:
                    raise ValueError('changed cells outside conservative support limits')
                desired=base.copy()
                desired[:,changed]=base[:,changed]+(proposal[:,changed]-internal[:,changed])*gain[:,0,0,0,None]
                packed,actual=_with_video(latent,session.shapes,desired)
                if not np.isfinite(actual).all() or not np.array_equal(actual[:,~changed],base[:,~changed]):
                    raise ValueError('actual native dtype changed exterior')
                real=np.any(actual!=base,axis=0)
                relative=float(np.sqrt(np.mean((actual-base)**2,dtype=np.float64))/max(np.sqrt(np.mean(base**2,dtype=np.float64)),1e-8))
                if not np.isfinite(relative) or relative>.035:raise ValueError('native dtype dose cap exceeded')
                if real.any():
                    np.save(session.dest/'R43_CORRECTED.npy',actual,allow_pickle=False)
                    result=packed
                    report.update(status='EXPERIMENTAL_APPLIED',applied=True,changed_cells=int(real.sum()),relative_rms=relative,final_sha256=digest(actual))
                else:report.update(status='NATIVE_DTYPE_NO_CHANGE',final_sha256=digest(base))
    except Exception as exc:
        result=latent;report.update(status='REJECTED_OR_FAILED',applied=False,changed_cells=0,error=f'{type(exc).__name__}: {exc}')
    finally:
        session.history=[];session.internal=None;session.completed=False;report['verify_wall_s']=time.perf_counter()-t
        try:write_json(session.dest/'R43_REPORT.json',report)
        except Exception as exc:
            print('[BART R43 GPU] report failed; native result retained:',exc,flush=True)
            return latent
        print('[BART R43 GPU]',report['status'],'changed_cells='+str(report['changed_cells']),session.dest,flush=True)
    return result

class BartR43Attach:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'model':('MODEL',),'mode':(['baseline','natural'],),'manifest':('STRING',)}}
    RETURN_TYPES=('MODEL','BART_R43_WITNESS');FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,model,mode,manifest):
        import comfy.patcher_extension as pe
        if any(model.model_options.get(k) for k in ('sampler_post_cfg_function','sampler_cfg_function','sampler_pre_cfg_function')):
            raise RuntimeError('BART R43: conflicting guidance hook')
        s=Session(mode,json.loads(manifest));patched=model.clone()
        patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,'bart_r43_gpu',s.outer)
        patched.set_model_sampler_post_cfg_function(s.post,disable_cfg1_optimization=False)
        return patched,s

class BartR43Verify:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'witness':('BART_R43_WITNESS',)}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,witness):return (verify(latent,witness),)
