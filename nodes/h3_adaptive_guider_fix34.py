"""FIX34: experimental motion-compensated correction of predicted H3 video latent during sampling."""
import logging
import math
import torch
import comfy.samplers
import comfy.utils
from .h3_adaptive_guider_fix32 import spatial_low
LOG = logging.getLogger(__name__)


def smoothstep(x):
    x=max(0.0,min(1.0,x))
    return x*x*(3.0-2.0*x)


def window_weight(progress, start, end, steps):
    if progress < start or progress > end:
        return 0.0
    # Half-step offset so discrete endpoint samples are not silently excluded.
    half=0.5/max(1,steps-1)
    width=max(0.12,half*2)
    fade_in=smoothstep((progress-start+half)/width)
    fade_out=1.0 if end >= 1.0 else smoothstep((end-progress+half)/width)
    return fade_in*fade_out


import torch.nn.functional as F


def _normalize(x):
    return (x-x.mean((-1,-2),keepdim=True))/x.std((-1,-2),keepdim=True,unbiased=False).clamp_min(.01)


def _pool(x, k=3):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)


def _warp(x, dx, dy):
    n,c,h,w=x.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
    gx=xx+dx; gy=yy+dy
    valid=(gx>=0)&(gx<w)&(gy>=0)&(gy<h)
    grid=torch.stack((2*gx.float()/max(1,w-1)-1,2*gy.float()/max(1,h-1)-1),-1)
    y=F.grid_sample(x.float(),grid,mode='nearest',padding_mode='border',align_corners=True)
    return y,valid[:,None]


def _match(a,b,r=3):
    # Fit even channels, validate on odd channels; no external model or CPU transfer.
    a,b=_normalize(a),_normalize(b)
    u,v=_pool(a[:,::2]),_pool(b[:,::2])
    n,c,h,w=u.shape
    pad=F.pad(v,(r,r,r,r),mode='replicate')
    best=torch.full_like(u[:,0],float('inf')); second=best.clone()
    dx=torch.zeros_like(best); dy=dx.clone()
    for y in range(-r,r+1):
        for x in range(-r,r+1):
            vshift=pad[:,:,r+y:r+y+h,r+x:r+x+w]
            cost=_pool((u-vshift).square().mean(1,keepdim=True),5)[:,0]+.002*(x*x+y*y)
            better=cost<best
            second=torch.where(better,best,torch.minimum(second,cost))
            best=torch.minimum(best,cost)
            dx=torch.where(better,x,dx); dy=torch.where(better,y,dy)
    hold_a=_pool(a[:,1::2]); hold_b=_pool(b[:,1::2]); hold_w,valid=_warp(hold_b,dx,dy)
    err=_pool((hold_a-hold_w).square().mean(1,keepdim=True),5)
    base=_pool((hold_a-hold_b).square().mean(1,keepdim=True),5)
    # Don't trust a nonzero shift that worsens independent channels.
    independent=(1-(err-base).clamp_min(0)/(.05+base)).clamp(0,1)
    quality=(1-err/.65).clamp(0,1)
    margin=((second-best)/(.03+best)*4).clamp(0,1)[:,None]
    conf=valid*quality*independent*(.4+.6*margin)
    return dx,dy,conf


def _pair(a,b):
    dx,dy,qa=_match(a,b); ex,ey,qb=_match(b,a)
    reverse,valid=_warp(torch.stack((ex,ey),1),dx,dy)
    cycle=(reverse[:,0]+dx).abs()+(reverse[:,1]+dy).abs()
    qb_w,_=_warp(qb,dx,dy)
    ca=qa*qb_w.sqrt()*(1-cycle[:,None]/2).clamp(0,1)*valid
    forward,valid=_warp(torch.stack((dx,dy),1),ex,ey)
    cycle=(forward[:,0]+ex).abs()+(forward[:,1]+ey).abs()
    qa_w,_=_warp(qa,ex,ey)
    cb=qb*qa_w.sqrt()*(1-cycle[:,None]/2).clamp(0,1)*valid
    return dx,dy,ca,ex,ey,cb


def adaptive_innovation(current, previous, amount, motion_protection, mask=None):
    if amount<=0 or current.shape[2]<5:
        return current,(0.,0.,0.,0.)
    x=current.float(); b,c,t,h,w=x.shape
    low=spatial_low(x); detail=x-low
    delta=x-previous.float(); dl=spatial_low(delta); innovation=delta-dl
    energy=spatial_low(innovation.square().mean(1,keepdim=True)).sqrt()
    relative=energy/energy.mean((3,4),keepdim=True).clamp_min(1e-6)
    # H3 native phases differ: compare normalized UPDATE energy only, never copy features.
    ft=lambda v:v.permute(0,2,1,3,4).reshape(-1,v.shape[1],h,w)
    un=lambda v:v.reshape(b,t-1,1,h,w).permute(0,2,1,3,4)
    # Align neighboring predicted clean latent positions; radius three latent cells.
    a=ft(x[:,:,:-1]); q=ft(x[:,:,1:]); dx,dy,ca,ex,ey,cb=_pair(a,q)
    right,_=_warp(ft(relative[:,:,1:]),dx,dy)
    left,_=_warp(ft(relative[:,:,:-1]),ex,ey)
    l=un(left)[:,:,:-1]; r=un(right)[:,:,1:]; lc=un(cb)[:,:,:-1]; rc=un(ca)[:,:,1:]
    center=relative[:,:,1:-1]
    # Both motion-aligned neighbors must agree that the central update is excessive.
    neighbor=torch.maximum(l,r)
    excess=((center-neighbor)/(center+neighbor+1e-6)).clamp(0,1)
    conf=torch.minimum(lc,rc).clamp(0,1)
    conf=conf*(1-.5*motion_protection*(1-conf))
    structure=spatial_low(dl.square().mean(1,keepdim=True)).sqrt()[:,:,1:-1]
    guard=1-motion_protection*structure/(structure+structure.mean((3,4),keepdim=True).clamp_min(1e-6))
    weight=(amount*excess*conf*guard).clamp(0,.5)
    correction=innovation[:,:,1:-1]*weight
    if mask is not None: correction=correction*mask[:,:,1:-1].to(correction).clamp(0,1)
    # Preserve spatial detail: cap local RMS and preferentially keep aligned updates.
    d=detail[:,:,1:-1]; de=spatial_low(d.square().mean(1,keepdim=True)).clamp_min(1e-12)
    ce=spatial_low(correction.square().mean(1,keepdim=True)).clamp_min(1e-12)
    dot=spatial_low((d*correction).mean(1,keepdim=True))/(de*ce).sqrt()
    cap=.12*(1-.65*dot.clamp(0,1))
    correction=correction*torch.minimum(torch.ones_like(ce),cap*(de/ce).sqrt())
    out=x.clone(); out[:,:,1:-1]-=correction; out[:,:,:2]=x[:,:,:2]
    result=out.to(current.dtype); change=result.float()-x
    rms=change.square().mean().sqrt(); rel=rms/x.square().mean().sqrt().clamp_min(1e-6)*100
    dr=rms/detail.square().mean().sqrt().clamp_min(1e-6)*100
    stats=torch.stack((rms,rel,dr,conf.mean())).detach().cpu().tolist()
    return result,tuple(stats)


class H3AdaptiveGuider34(comfy.samplers.CFGGuider):
    def __init__(self, model, strength, start, end, motion):
        super().__init__(model)
        self.strength, self.start, self.end, self.motion = strength, start, end, motion
        self._prev = None
        self._shapes = None
        self._mask = None
        self._calls = 0
        self._applied = 0

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        self._prev = None
        self._calls = self._applied = 0
        self._prev_idx = None
        self._sum_rel = self._max_rel = 0.0
        self._shapes = latent_shapes
        self._mask = None
        if self.strength > 0:
            if not latent_shapes or len(latent_shapes) != 2 or len(latent_shapes[0]) != 5 or latent_shapes[0][1] != 24 or len(latent_shapes[1]) != 4 or latent_shapes[1][1] != 32:
                raise RuntimeError('FIX34: expected native H3 packed video [B,24,T,H,W] + audio [B,32,2,T]. Set strength=0 for stock guider.')
            if denoise_mask is not None:
                self._mask = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[0]
            # Store only the small sigma schedule; use the actual schedule index.
            self._schedule = sigmas.detach().float().cpu().flatten()
            LOG.info('[BART FIX34] active strength=%.2f window=%.2f..%.2f video=%s audio=%s', self.strength,self.start,self.end,latent_shapes[0],latent_shapes[1])
        try:
            result = super().inner_sample(noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
            if self.strength > 0:
                LOG.info('[BART FIX34] finished: %d denoiser calls, %d correction passes, mean change=%.4f%% max=%.4f%%',self._calls,self._applied,self._sum_rel/max(1,self._applied),self._max_rel)
            return result
        finally:
            self._prev = self._mask = self._shapes = None

    def predict_noise(self, x, timestep, model_options=None, seed=None):
        options = {} if model_options is None else model_options
        prediction = super().predict_noise(x, timestep, options, seed)
        if self.strength <= 0:
            return prediction
        self._calls += 1
        if self._shapes is None:
            raise RuntimeError('FIX34: missing H3 latent shape metadata')
        video, audio = comfy.utils.unpack_latents(prediction, self._shapes)
        sigma = timestep.detach().float().flatten()[0].cpu()
        idx = int((self._schedule[:-1]-sigma).abs().argmin())
        # Do not treat repeated or backwards schedule evaluations as new steps.
        if self._prev_idx is not None and idx <= self._prev_idx:
            return prediction
        previous = self._prev
        self._prev = video.detach().clone()
        self._prev_idx = idx
        steps=self._schedule.numel()-1
        progress=idx/max(1,steps-1)
        fade=window_weight(progress,self.start,self.end,steps)
        if previous is None or fade <= 0:
            return prediction
        corrected, stats = adaptive_innovation(video, previous, self.strength*fade, self.motion, self._mask)
        rms, rel, detail_rel, alignment_conf=stats
        self._sum_rel+=rel
        self._max_rel=max(self._max_rel,rel)
        LOG.info('[BART FIX34] step=%d/%d sigma=%.6g weight=%.3f delta_rms=%.6f change=%.4f%% detail_change=%.4f%% alignment_conf=%.4f',idx+1,steps,float(sigma),self.strength*fade,rms,rel,detail_rel,alignment_conf)
        packed, _ = comfy.utils.pack_latents([corrected,audio])
        if packed.shape != prediction.shape or packed.dtype != prediction.dtype:
            raise RuntimeError('FIX34: packed output shape/dtype mismatch')
        self._applied += 1
        return packed


class BartH3AdaptiveGuiderFIX34:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model':('MODEL',), 'conditioning':('CONDITIONING',),
            'strength':('FLOAT',{'default':0.50,'min':0.0,'max':0.5,'step':0.05}),
            'start':('FLOAT',{'default':0.15,'min':0.0,'max':0.95,'step':0.05}),
            'end':('FLOAT',{'default':1.0,'min':0.05,'max':1.0,'step':0.05}),
            'motion_protection':('FLOAT',{'default':0.30,'min':0.0,'max':1.0,'step':0.05})}}
    RETURN_TYPES=('GUIDER',)
    RETURN_NAMES=('GUIDER',)
    FUNCTION='get_guider'
    CATEGORY='BART/H3'
    def get_guider(self, model, conditioning, strength, start, end, motion_protection):
        if start >= end:
            raise ValueError('FIX34: start must be lower than end')
        # True baseline: instantiate stock CFGGuider, not custom subclass.
        guider = comfy.samplers.CFGGuider(model) if strength == 0 else H3AdaptiveGuider34(model,strength,start,end,motion_protection)
        guard=getattr(model,'_bart_native39_guard',None)
        if guard is not None:
            from ..modules.quality_master.native_memory import verify_guider_conditioning
            entries=verify_guider_conditioning(guard,conditioning)
        guider.inner_set_conds({'positive':conditioning})
        if guard is not None:
            guard['verified']=True
            LOG.info('BART NATIVE39 FIX: guider verified clip=%s motion_source=%s quality_source=%s index=%s entries=%s',guard['clip'],guard['motion_source'],guard['quality_source'],guard['index'],entries)
        return (guider,)

NODE_CLASS_MAPPINGS={'BartH3AdaptiveGuiderFIX34':BartH3AdaptiveGuiderFIX34}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3AdaptiveGuiderFIX34':'H3 Motion Compensated Guider FIX34 𝘽𝘼𝙍𝙏'}
