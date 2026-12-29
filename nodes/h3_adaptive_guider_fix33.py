"""FIX33: experimental adaptive correction of predicted H3 video latent during sampling."""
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


def adaptive_innovation(current, previous, amount, motion_protection, mask=None):
    if amount <= 0 or current.shape[2] < 5:
        return current, (0.0,0.0,0.0)
    x=current.float()
    low=spatial_low(x)
    detail=x-low
    delta=x-previous.float()
    delta_low=spatial_low(delta)
    innovation=delta-delta_low
    # Per-position normalization: do not flatten the native H3 phase energies.
    energy=spatial_low(innovation.square().mean(1,keepdim=True)).sqrt()
    level=energy.mean((3,4),keepdim=True).clamp_min(1e-6)
    relative=energy/level
    center=relative[:,:,1:-1]
    neighbors=(relative[:,:,:-2]+relative[:,:,2:])*0.5
    excess=((center-neighbors)/(center+neighbors+1e-6)).clamp(0,1)
    confidence=(excess*2.0).clamp(0,1)
    confidence=confidence.square()*(3-2*confidence)
    # Coarse structure change across evaluations and temporal positions.
    structure=spatial_low(delta_low.square().mean(1,keepdim=True)).sqrt()
    ss=structure.mean((3,4),keepdim=True).clamp_min(1e-6)
    guard=1-motion_protection*structure/(structure+ss)
    dl=(low[:,:,1:-1]-low[:,:,:-2]).square().mean(1,keepdim=True).sqrt()
    dr=(low[:,:,1:-1]-low[:,:,2:]).square().mean(1,keepdim=True).sqrt()
    temporal=spatial_low(torch.maximum(dl,dr))
    ts=temporal.mean((3,4),keepdim=True).clamp_min(1e-6)
    tg=1-motion_protection*temporal/(temporal+ts)
    weight=(amount*confidence*guard[:,:,1:-1]*tg).clamp(0,0.5)
    correction=innovation[:,:,1:-1]*weight
    if mask is not None:
        correction=correction*mask[:,:,1:-1].to(correction).clamp(0,1)
    # Bound correction by local spatial detail RMS; protect detail-aligned
    # updates more strongly when damping would remove existing texture.
    d=detail[:,:,1:-1]
    de=spatial_low(d.square().mean(1,keepdim=True)).clamp_min(1e-12)
    ce=spatial_low(correction.square().mean(1,keepdim=True)).clamp_min(1e-12)
    alignment=spatial_low((d*correction).mean(1,keepdim=True))/(de*ce).sqrt()
    cap=0.12*(1-0.65*alignment.clamp(0,1))
    correction=correction*torch.minimum(torch.ones_like(ce),cap*(de/ce).sqrt())
    out=x.clone()
    out[:,:,1:-1]-=correction
    out[:,:,:2]=x[:,:,:2]
    result=out.to(current.dtype)
    # Log actual post-cast changes, not merely requested strength.
    change=result.float()-x
    rms=change.square().mean().sqrt()
    rel=rms/x.square().mean().sqrt().clamp_min(1e-6)*100
    detail_rel=rms/detail.square().mean().sqrt().clamp_min(1e-6)*100
    stats=torch.stack((rms,rel,detail_rel)).detach().cpu().tolist()
    return result, tuple(stats)


class H3AdaptiveGuider33(comfy.samplers.CFGGuider):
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
                raise RuntimeError('FIX33: expected native H3 packed video [B,24,T,H,W] + audio [B,32,2,T]. Set strength=0 for stock guider.')
            if denoise_mask is not None:
                self._mask = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[0]
            # Store only the small sigma schedule; use the actual schedule index.
            self._schedule = sigmas.detach().float().cpu().flatten()
            LOG.info('[BART FIX33] active strength=%.2f window=%.2f..%.2f video=%s audio=%s', self.strength,self.start,self.end,latent_shapes[0],latent_shapes[1])
        try:
            result = super().inner_sample(noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
            if self.strength > 0:
                LOG.info('[BART FIX33] finished: %d denoiser calls, %d correction passes, mean change=%.4f%% max=%.4f%%',self._calls,self._applied,self._sum_rel/max(1,self._applied),self._max_rel)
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
            raise RuntimeError('FIX33: missing H3 latent shape metadata')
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
        rms, rel, detail_rel=stats
        self._sum_rel+=rel
        self._max_rel=max(self._max_rel,rel)
        LOG.info('[BART FIX33] step=%d/%d sigma=%.6g weight=%.3f delta_rms=%.6f change=%.4f%% detail_change=%.4f%%',idx+1,steps,float(sigma),self.strength*fade,rms,rel,detail_rel)
        packed, _ = comfy.utils.pack_latents([corrected,audio])
        if packed.shape != prediction.shape or packed.dtype != prediction.dtype:
            raise RuntimeError('FIX33: packed output shape/dtype mismatch')
        self._applied += 1
        return packed


class BartH3AdaptiveGuiderFIX33:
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
            raise ValueError('FIX33: start must be lower than end')
        # True baseline: instantiate stock CFGGuider, not custom subclass.
        guider = comfy.samplers.CFGGuider(model) if strength == 0 else H3AdaptiveGuider33(model,strength,start,end,motion_protection)
        guider.inner_set_conds({'positive':conditioning})
        return (guider,)

NODE_CLASS_MAPPINGS={'BartH3AdaptiveGuiderFIX33':BartH3AdaptiveGuiderFIX33}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3AdaptiveGuiderFIX33':'H3 Adaptive Temporal Guider FIX33 𝘽𝘼𝙍𝙏'}
