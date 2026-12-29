"""FIX32: in-denoising temporal innovation damping for native ComfyUI H3 AV.
No model forwards added; stock sampler and schedule retained. Experimental.
"""
import logging
import torch
import torch.nn.functional as F
import comfy.samplers
import comfy.utils

LOG = logging.getLogger(__name__)


def spatial_low(x):
    return F.avg_pool3d(x, (1,3,3), stride=1, padding=(0,1,1), count_include_pad=False)


def damp_innovation(current, previous, amount, motion_protection, mask=None):
    """Correct a temporal outlier in the *update* of spatial detail.
    No cross-frame copying: neighboring positions are used only for confidence.
    First two and final latent positions are protected. Inputs are unchanged.
    """
    if amount <= 0 or current.shape[2] < 5:
        return current
    x = current.float()
    prev = previous.float()
    low = spatial_low(x)
    delta = x - prev
    delta_low = spatial_low(delta)
    innovation = delta - delta_low
    # Per-position normalization avoids forcing different H3 temporal phases
    # to have identical amplitudes. Spatial outliers are judged relatively.
    energy = innovation.square().mean(1, keepdim=True).sqrt()
    energy = spatial_low(energy)
    level = energy.mean((3,4), keepdim=True).clamp_min(1e-6)
    rel = energy / level
    center = rel[:,:,1:-1]
    neighbors = (rel[:,:,:-2] + rel[:,:,2:]) * 0.5
    excess = ((center-neighbors)/(center+neighbors+1e-6)).clamp(0,1)
    # Protect changes to coarse structure across denoising evaluations.
    structure = delta_low.square().mean(1,keepdim=True).sqrt()
    structure_scale = structure.mean((3,4),keepdim=True).clamp_min(1e-6)
    guard = 1 - motion_protection * structure/(structure+structure_scale)
    # Strong temporal structural changes (motion/cuts) lower confidence.
    dl = (low[:,:,1:-1]-low[:,:,:-2]).square().mean(1,keepdim=True).sqrt()
    dr = (low[:,:,1:-1]-low[:,:,2:]).square().mean(1,keepdim=True).sqrt()
    temporal = torch.maximum(dl,dr)
    ts = temporal.mean((3,4),keepdim=True).clamp_min(1e-6)
    tg = 1 - motion_protection * temporal/(temporal+ts)
    weight = (amount*excess*guard[:,:,1:-1]*tg).clamp(0,0.5)
    correction = innovation[:,:,1:-1]*weight
    if mask is not None:
        correction = correction * mask[:,:,1:-1].to(correction).clamp(0,1)
    out = x.clone()
    out[:,:,1:-1] -= correction
    out[:,:,:2] = x[:,:,:2]
    return out.to(current.dtype)


class H3AdaptiveGuider(comfy.samplers.CFGGuider):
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
        self._shapes = latent_shapes
        self._mask = None
        if self.strength > 0:
            if not latent_shapes or len(latent_shapes) != 2 or len(latent_shapes[0]) != 5 or latent_shapes[0][1] != 24 or len(latent_shapes[1]) != 4 or latent_shapes[1][1] != 32:
                raise RuntimeError('FIX32: expected native H3 packed video [B,24,T,H,W] + audio [B,32,2,T]. Set strength=0 for stock guider.')
            if denoise_mask is not None:
                self._mask = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[0]
            # Store only the small sigma schedule; use the actual schedule index.
            self._schedule = sigmas.detach().float().cpu().flatten()
            LOG.info('[BART FIX32] active strength=%.2f window=%.2f..%.2f video=%s audio=%s', self.strength,self.start,self.end,latent_shapes[0],latent_shapes[1])
        try:
            result = super().inner_sample(noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
            if self.strength > 0:
                LOG.info('[BART FIX32] finished: %d denoiser calls, %d correction passes',self._calls,self._applied)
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
            raise RuntimeError('FIX32: missing H3 latent shape metadata')
        video, audio = comfy.utils.unpack_latents(prediction, self._shapes)
        previous = self._prev
        self._prev = video.detach().clone()
        sigma = timestep.detach().float().flatten()[0].cpu()
        idx = int((self._schedule[:-1]-sigma).abs().argmin())
        progress = idx / max(1, self._schedule.numel()-2)
        if previous is None or progress < self.start or progress > self.end:
            return prediction
        # Smooth ramp at both ends of the chosen step window.
        fade = min(1.0, (progress-self.start)/0.12, (self.end-progress)/0.12)
        if fade <= 0:
            return prediction
        corrected = damp_innovation(video, previous, self.strength*fade, self.motion, self._mask)
        packed, _ = comfy.utils.pack_latents([corrected,audio])
        if packed.shape != prediction.shape or packed.dtype != prediction.dtype:
            raise RuntimeError('FIX32: packed output shape/dtype mismatch')
        self._applied += 1
        return packed


class BartH3AdaptiveGuiderFIX32:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model':('MODEL',), 'conditioning':('CONDITIONING',),
            'strength':('FLOAT',{'default':0.25,'min':0.0,'max':0.5,'step':0.05}),
            'start':('FLOAT',{'default':0.15,'min':0.0,'max':0.95,'step':0.05}),
            'end':('FLOAT',{'default':0.90,'min':0.05,'max':1.0,'step':0.05}),
            'motion_protection':('FLOAT',{'default':0.60,'min':0.0,'max':1.0,'step':0.05})}}
    RETURN_TYPES=('GUIDER',)
    RETURN_NAMES=('GUIDER',)
    FUNCTION='get_guider'
    CATEGORY='BART/H3'
    def get_guider(self, model, conditioning, strength, start, end, motion_protection):
        if start >= end:
            raise ValueError('FIX32: start must be lower than end')
        # True baseline: instantiate stock CFGGuider, not custom subclass.
        guider = comfy.samplers.CFGGuider(model) if strength == 0 else H3AdaptiveGuider(model,strength,start,end,motion_protection)
        guider.inner_set_conds({'positive':conditioning})
        return (guider,)

NODE_CLASS_MAPPINGS={'BartH3AdaptiveGuiderFIX32':BartH3AdaptiveGuiderFIX32}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3AdaptiveGuiderFIX32':'H3 Adaptive Temporal Guider FIX32 𝘽𝘼𝙍𝙏'}
