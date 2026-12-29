"""Experimental L05 local-dose controller. Synthetic calibration, not H3-validated.
No extra model inference. Audio untouched by the packed adapter. No external weights.
"""
import json
import time
import math
from .l05_noise import NoiseScan, restore_noise
from .l05_real import RealL05
from collections import Counter
from pathlib import Path
import torch
from .engine_studio import bands, energy, view_video, replace_video, StudioSession

def rms(x): return x.square().mean().sqrt()
def curve(x): return x[:,:,1:-1]-(x[:,:,:-2]+x[:,:,2:])*.5
def q(x,p): return torch.quantile(x.flatten(),p)

class XRay:
    def __init__(self):
        self.cfg=json.loads(Path(__file__).with_name('genesis_l05_classifier.json').read_text()); self.k=0; self.anchor=None; self.prev=None; self.last=None; self.streak=0; self.params=None
    @torch.no_grad()
    def measure(self,x):
        lo,hi=bands(x); e=energy(hi); self.k+=1
        if self.k<=3: self.anchor=x.clone(); self.alo=lo; self.ahi=hi; self.ae=e
        a=self.anchor; d=x-a; step=x-self.prev if self.prev is not None else torch.zeros_like(x); self.prev=x.clone()
        scale=rms(a).clamp_min(1e-6); es=rms(self.ahi).clamp_min(1e-6); m=energy(d)/scale; ds=energy(step)/scale; cc=energy(curve(x))/scale
        mean=d.mean((3,4),keepdim=True); globalmean=mean.mean(2,keepdim=True); flick=curve(mean)
        rough=m[0,0]>torch.maximum(m.new_tensor(.18),q(m,.5)*3)
        f=torch.stack([x.new_tensor(self.k/12),rms(x)/scale,rms(d)/scale,rms(step)/scale,q(m,.99),q(m,.5),q(ds,.99),q(cc,.99),q(cc,.5),rms(curve(x))/rms(curve(a)).clamp_min(1e-6),rms(hi)/es,q(e/(self.ae+.01),.1),q(e/(self.ae+.01),.9),rms(hi-self.ahi)/es,rms(lo-self.alo)/scale,rms(globalmean)/scale,rms(mean-globalmean)/scale,rms(flick)/scale,rms(d-mean)/scale,rms(step-step.mean((3,4),keepdim=True))/scale,rms(bands(step)[1])/es,rough.float().mean(),rms(hi[:,:,1:]-hi[:,:,:-1])/es])
        if self.params is None:self.params=[torch.tensor(self.cfg[k],device=x.device,dtype=x.dtype) for k in ('mean','scale','coef','intercept')]
        mu,sd,w,b=self.params; p=torch.softmax(w@((f-mu)/sd)+b,0); conf,idx=p.max(0); conf,idx=float(conf),int(idx); kind=self.cfg['classes'][idx]
        self.raw_kind=kind
        self.drift=float(f[2]);self.step_drift=float(f[3])
        if self.k<=3:kind='clean'
        elif conf<.80:kind='unknown'
        self.streak=self.streak+1 if kind==self.last else 1;self.last=kind
        return kind,conf,self.streak>=2 and kind not in ('clean','unknown')

@torch.no_grad()
def scalpel(x,a,threshold=2.5):
    from scipy.ndimage import label
    d=x-a;d=d-d.flatten(2).median(-1).values[:,:,None,None,None]
    e=d.square().mean(1,keepdim=True).sqrt();med=e.median();mad=(e-med).abs().median();tau=torch.maximum(med+(6*threshold/2.5)*1.4826*mad,.12*rms(a)).clamp_min(1e-6)
    raw=e>tau;cc,n=label(raw[0,0].cpu().numpy());mask=torch.zeros_like(raw);delta=torch.zeros_like(d);confidence=torch.zeros_like(e)
    # Filter by component size on CPU before any per-component device transfers.
    import numpy as np
    sizes=np.bincount(cc.ravel(),minlength=n+1)
    ids=np.flatnonzero((sizes>=6)&(sizes<=cc.size*.25));ids=ids[ids!=0]
    # Ambiguous fragmented maps are not a safe target for surgery.
    if len(ids)>64:
        return mask,delta,confidence,e,tau
    for i in ids:
        part=torch.as_tensor(cc==i,device=x.device)
        if float(part.float().mean((1,2)).max())>.65:continue
        vals=d[0,:,part];direction=vals.median(1).values;norm=direction.norm().clamp_min(1e-8);proj=(vals*(direction/norm)[:,None]).sum(0);cos=proj/vals.norm(dim=0).clamp_min(1e-8)
        if float((cos>.80).float().mean())<.85:continue
        select=(cos>.80)&(proj>norm*.45)&(proj<norm*1.75);p=part.nonzero()[select]
        if len(p)<6:continue
        t,h,w=p.T;mask[0,0,t,h,w]=True;delta[0,:,t,h,w]=-direction[:,None];confidence[0,0,t,h,w]=cos[select].clamp(0,1)
    mask[:,:,0]=False;mask[:,:,-1]=False
    return mask,torch.where(mask,delta,0.),torch.where(mask,confidence,0.),e,tau

# Tuned on a separate synthetic development set. Global cap is safety only.
WEIGHTS=(.25,.45,.20,.10)
class L05:
    def __init__(self,cap=.12,threshold=2.5,weights=WEIGHTS,gain=1.6,steps=12):
        self.cap=float(cap);self.threshold=float(threshold);self.weights=weights;self.gain=gain;self.steps=max(1,int(steps));self.xr=XRay();self.prev_severity=None;self.hold=0;self.pending_mask=None;self.pending_delta=None;self.pending_step=0;self.noise=NoiseScan()
    @torch.no_grad()
    def step(self,x,enabled=True,known_cut=False,sigma=None):
        rec=dict(kind='off',confidence=0.,confirmed=False,actual=0.,reason='off',mask=None,dose=None,route='none',voxels=0,overlap=0.,trust=0.,local_temperature=0.,requested_rms=0.,drift=0.,step_drift=0.,raw_kind='none')
        if not enabled or self.cap==0:return x,rec
        if x.ndim!=5 or x.shape[0]!=1 or not x.is_floating_point() or x.shape[2]<3 or not bool(torch.isfinite(x).all()):raise ValueError('L05: expected finite single video [1,C,T,H,W], T>=3')
        v=x.float();kind,conf,confirmed=self.xr.measure(v);rec.update(kind=kind,confidence=conf,confirmed=confirmed,reason='monitor',raw_kind=self.xr.raw_kind,drift=self.xr.drift,step_drift=self.xr.step_drift)
        if known_cut:
            self.noise=NoiseScan();self.xr=XRay();self.pending_step=0
            self.hold=0;self.prev_severity=None;self.pending_mask=None;self.pending_delta=None;rec['reason']='known_cut';return x,rec
        noise=self.noise.measure(v,sigma)
        if noise is not None:rec.update(noise_channels=noise['active'],noise_cos=noise['cos'],noise_ratio=noise['ratio'],noise_floor_ratio=noise['max_ratio'])
        if self.xr.k-self.pending_step>2:self.pending_mask=None;self.pending_delta=None
        if self.xr.k<=3:rec['reason']='reference_warmup';return x,rec
        if self.xr.raw_kind in ('hidden_noise','weak_noise') and conf>=.55 and noise is not None:
            if noise['active'] or kind in ('hidden_noise','weak_noise'):
                return restore_noise(x,v,noise,rec,self.cap,self.weights,self.gain,min(1.,self.xr.k/self.steps))
        a=self.xr.anchor
        # Unknown is a lack of classifier confidence, not evidence of a clean latent.
        # Only allow the independent local scan to override uncertainty, never a confident
        # different diagnosis. Require repeated spatial AND directional agreement.
        if kind in ('local','unknown'):
            mask,delta,trust,e,tau=scalpel(v,a,self.threshold)
            rec['route']='local_confirmed' if confirmed and kind=='local' else 'local_independent'
            rec['scan_voxels']=int(mask.sum())
            if rec['route']=='local_independent':
                prev,prev_d=self.pending_mask,self.pending_delta
                self.pending_mask=mask.detach();self.pending_delta=delta.detach() if bool(mask.any()) else None;self.pending_step=self.xr.k
                if prev is None or prev_d is None or not bool(mask.any()):
                    rec['reason']='scan_wait' if bool(mask.any()) else 'scan_empty';self.prev_severity=None;return x,rec
                both=mask & prev;union=mask | prev
                overlap=float(both.sum()/union.sum().clamp_min(1));rec['overlap']=overlap
                # The intersection protects new/uncertain border voxels; direction must agree.
                cosine=(delta*prev_d).sum(1,keepdim=True)/(delta.square().sum(1,keepdim=True).sqrt()*prev_d.square().sum(1,keepdim=True).sqrt()).clamp_min(1e-8)
                mask=both & (cosine>=.90)
                if overlap<.60 or int(mask.sum())<6:
                    rec['reason']='scan_unstable';self.prev_severity=None;return x,rec
                delta=torch.where(mask,delta,0.);trust=torch.where(mask,trust*cosine.clamp(0,1)*.75,0.)
            else:
                self.pending_mask=mask.detach();self.pending_delta=delta.detach() if bool(mask.any()) else None;self.pending_step=self.xr.k
        elif confirmed and kind=='flicker':
            self.pending_mask=None;self.pending_delta=None;rec['route']='flicker_confirmed'
            shift=(v-a).mean((3,4),keepdim=True);mid=curve(shift);delta=torch.zeros_like(v);delta[:,:,1:-1]=(-.5*mid).expand_as(v[:,:,1:-1]);e=delta.square().mean(1,keepdim=True).sqrt();tau=(.10*rms(v)).clamp_min(1e-6);mask=e>tau;delta=torch.where(mask,delta,0.);trust=mask.float()*conf
        else:
            self.prev_severity=None
            rec['reason']='clean' if kind=='clean' else ('unconfirmed' if not confirmed else 'unsupported_kind');return x,rec
        rec['mask']=mask;rec['voxels']=int(mask.sum())
        if not rec['voxels']:self.prev_severity=None;rec['reason']='scan_veto';return x,rec
        rec['trust']=float(trust[mask].mean());rec['local_temperature']=float((e[mask]/tau).mean())
        # Local damage magnitude, temperature above detection threshold, growth, phase.
        residual=delta.square().mean(1,keepdim=True).sqrt();scale=rms(a).clamp_min(1e-6)
        R=(residual/(.6*scale)).clamp(0,1);T=((e/tau-1)/2).clamp(0,1)
        V=torch.zeros_like(R) if self.prev_severity is None else ((e-self.prev_severity)/(.3*scale)).clamp(0,1)
        self.prev_severity=e.detach();F=min(1.,self.xr.k/self.steps)
        w=self.weights;alpha=(self.gain*(w[0]*R+w[1]*T+w[2]*V+w[3]*F)*trust).clamp(0,1)*mask
        rec['requested_rms']=float(rms(alpha*delta)/rms(v).clamp_min(1e-8))
        # Verify using temporal residual and independent spatial high-frequency guard.
        support=(mask[:,:,1:-1]|mask[:,:,:-2]|mask[:,:,2:]).expand_as(curve(v));outside=(~mask).expand_as(v)
        def quality(z):return rms(curve(z-a)[support]) if bool(support.any()) else v.new_tensor(0.)
        q0=quality(v);h0=rms(bands(v)[1]);base=rms(v).clamp_min(1e-8)
        for factor in (1.,.5,.25):
            dose=alpha*factor;change=dose*delta;lim=(self.cap*base/rms(change).clamp_min(1e-9)).clamp(max=1);dose=dose*lim
            y=torch.where(mask,(v+dose*delta).to(x.dtype),x);yf=y.float();actual=rms(yf-v)/base;q1=quality(yf);h1=rms(bands(yf)[1]);
            if bool((actual>1e-9)&(actual<=self.cap+1e-6)&(q1<=q0*.995)&(h1>=.90*h0)&(h1<=1.10*h0)&torch.isfinite(y).all()) and torch.equal(y[outside],x[outside]):
                rec.update(actual=float(actual),reason='accepted',dose=dose,quality_before=float(q0),quality_after=float(q1),hf_ratio=float(h1/h0.clamp_min(1e-8)));return y,rec
        rec['reason']='verify_veto';rec.update(quality_before=float(q0),quality_after=float(q1),candidate_rms=float(actual),hf_ratio=float(h1/h0.clamp_min(1e-8)));return x,rec

class L05Session(StudioSession):
    def __init__(self,owner,clip_index,cap,threshold,steps,live=False):
        super().__init__(owner,clip_index);self.cap=cap;self.threshold=threshold;self.steps=steps;self.map=None;self.peak=0.;self.rejected=0;self.kind='none';self.live=bool(live);self.live_seconds=0.;self.live_run=None;self._cpu_sigmas=None
    def make_controller(self):return RealL05(self.cap,self.threshold,steps=self.steps)
    def notify(self,phase):pass # Separate from G06 status; console and real mask preview below.
    def outer(self,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=None):
        if self.active:raise RuntimeError('L05: concurrent sampler reuse')
        view_video(noise,latent_shapes);view_video(latent_image,latent_shapes)
        if denoise_mask is not None:raise RuntimeError('L05: masked sampler not validated')
        self.completed=False;self.calls=0;self.applied=0;self.map=None;self.peak=0.;self.rejected=0;self.kind='none';self.reasons=Counter();self.engine_seconds=0.;self.last_applied_route='none';self.shapes=latent_shapes;self.controller=self.make_controller();self.active=True
        try:
            self._cpu_sigmas=[float(s) for s in sigmas.detach().to(device='cpu',dtype=torch.float32).flatten().tolist()] if isinstance(sigmas,torch.Tensor) else ([float(s) for s in sigmas] if sigmas is not None else None)
        except Exception:
            self._cpu_sigmas=None
        self.controller.live=self.live and bool(self.owner);self.live_seconds=0.
        if self.controller.live:
            from .xray_live import begin
            begin(self)
        from .performance import log as perf_log
        perf_log('sampler_enter',clip_index=self.clip_index,engine='L05',microlaser=bool(getattr(self.controller,'microlaser',False)),xray_live=bool(self.live))
        sample_started=time.perf_counter()
        print(f'[BART L05] ACTIVE clip={self.clip_index} cap={self.cap} threshold={self.threshold}; RC22 real-trajectory scan + local dose; original model dtype',flush=True)
        try:
            result=executor(noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=latent_shapes)
            if not self.calls:raise RuntimeError('L05: no denoising callbacks; disable mask')
            self.completed=True;return result
        finally:
            if self.live_run:
                from .xray_live import finish
                finish(self)
            self.active=False;self.shapes=None;self.controller=None;self._cpu_sigmas=None
            perf_log('sampler_exit',clip_index=self.clip_index,completed=bool(self.completed),calls=self.calls,applied=self.applied,sampler_wall_s=round(time.perf_counter()-sample_started,3),engine_hook_wall_s=round(self.engine_seconds,3),xray_transport_s=round(self.live_seconds,3))
    @torch.no_grad()
    def post(self,args):
        if not self.active:raise RuntimeError('L05: callback outside sampling')
        started=time.perf_counter();x=args['denoised'];v,n=view_video(x,self.shapes)
        _raw_s=args.get('sigma',args.get('timestep'))
        if isinstance(_raw_s,(int,float)):
            sigma=float(_raw_s)
        elif isinstance(_raw_s,torch.Tensor) and _raw_s.numel():
            if _raw_s.device.type=='cpu':
                sigma=float(_raw_s.flatten()[0].item())
            elif self._cpu_sigmas is not None and self.calls < len(self._cpu_sigmas):
                sigma=float(self._cpu_sigmas[self.calls])
            else:
                sigma=float(_raw_s.flatten()[0].item())
        else:
            sigma=None
        sigma=sigma if sigma is not None and math.isfinite(sigma) else None
        setup_ms=(time.perf_counter()-started)*1000;controller_started=time.perf_counter()
        out,r=self.controller.step(v,sigma=sigma)
        controller_ms=(time.perf_counter()-controller_started)*1000;pack_started=time.perf_counter()
        self.calls+=1;self.kind=r['kind'];self.reasons[r['reason']]+=1;self.rejected+=r['reason'] in ('scan_veto','verify_veto','scan_unstable')
        if self.map is None:self.map=torch.zeros_like(v[:,:1],dtype=torch.float32)
        result=x
        if r['reason']=='accepted':self.last_applied_route=r['route'];self.applied+=1;self.peak=max(self.peak,r['actual']);self.map=torch.maximum(self.map,r['dose']);result=replace_video(x,out,n)
        elapsed=time.perf_counter()-started;self.engine_seconds+=elapsed
        print(f'[BART OPT R24] k={self.calls} view_sigma_ms={setup_ms:.1f} controller_ms={controller_ms:.1f} pack_enqueue_ms={(time.perf_counter()-pack_started)*1000:.1f}',flush=True)
        if self.live_run:
            from .xray_live import publish_step
            publish_step(self,r,tuple(v.shape),sigma,elapsed)
        print(f"[BART L05] STEP clip={self.clip_index} k={self.calls} shape={tuple(v.shape)} dtype={v.dtype} raw={r['raw_kind']} kind={r['kind']} conf={r['confidence']:.4f} confirmed={int(r['confirmed'])} drift={r['drift']:.4f} step_drift={r['step_drift']:.4f} route={r['route']} scan={r.get('scan_voxels',0)} voxels={r['voxels']} overlap={r['overlap']:.3f} trust={r['trust']:.3f} local_e_tau={r['local_temperature']:.3f} requested_rms={r['requested_rms']:.6f} actual={r['actual']:.6f} q0={r.get('quality_before',-1):.6f} q1={r.get('quality_after',-1):.6f} hf_ratio={r.get('hf_ratio',-1):.4f} beta={r.get('beta',0):.4f} sigma={sigma} noise_channels={r.get('noise_channels',0)} noise_cos={r.get('noise_cos',0):.3f} noise_ratio={r.get('noise_ratio',0):.3f} noise_floor_ratio={r.get('noise_floor_ratio',0):.3f} coherent_change={r.get('coherent_change',-1):.4f} low_change={r.get('low_change',-1):.4f} reason={r['reason']} hook_ms={elapsed*1000:.1f}",flush=True)
        return result

class BartL05Attach:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'model':('MODEL',),'cap':('FLOAT',{'default':.12,'min':0,'max':.25}),'threshold':('FLOAT',{'default':2.5,'min':1,'max':8}),'steps':('INT',{'default':12,'min':1}),'owner':('STRING',{'default':''}),'clip_index':('INT',{'default':1,'min':1,'max':30})},'optional':{'live':('BOOLEAN',{'default':False})}}
    RETURN_TYPES=('MODEL','BART_L05_WITNESS');FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,model,cap,threshold,steps,owner,clip_index,live=False):
        import comfy.patcher_extension as pe
        if any(model.model_options.get(k) for k in ('sampler_post_cfg_function','sampler_cfg_function','sampler_pre_cfg_function')):raise RuntimeError('L05: conflicting guidance hook; disable other experimental motors')
        patched=model.clone();session=L05Session(owner,clip_index,cap,threshold,steps,live);patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,'bart_l05',session.outer);patched.set_model_sampler_post_cfg_function(session.post,disable_cfg1_optimization=False);return patched,session

class BartL05Verify:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'witness':('BART_L05_WITNESS',)}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,witness):
        if not witness.completed or not witness.calls:raise RuntimeError('L05: sampler not verified')
        print(f'[BART L05] VERIFIED clip={witness.clip_index} calls={witness.calls} applied={witness.applied} rejected={witness.rejected} peak_global_RMS={witness.peak:.6f} last={witness.kind} last_applied_route={witness.last_applied_route} hook_wall_s={witness.engine_seconds:.3f} reasons={dict(witness.reasons)}',flush=True)
        if witness.owner and witness.map is not None:
            from .latent_temporal_mask import publish_preview
            publish_preview(witness.map,1.,witness.owner)
        witness.map=None;return (latent,)
