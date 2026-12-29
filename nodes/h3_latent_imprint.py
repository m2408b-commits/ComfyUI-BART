"""Experimental H3 latent phase balance; offline, no sampler."""
import os
import torch
import torch.nn.functional as F
import folder_paths
from safetensors.torch import load_file

def balance(z, strength, detail=0.25, motion=0.75):
    x=z.float()
    if strength == 0: return z.clone()
    if x.ndim != 5 or x.shape[1] != 24 or x.shape[2] < 15: raise ValueError('Expected H3 [B,24,T,H,W], T >= 15')
    # Fit phase gains to spatial high-frequency RMS, not global latent mean.
    b,c,t,h,w=x.shape
    flat=x.transpose(1,2).reshape(b*t,c,h,w)
    low=F.avg_pool2d(F.pad(flat,(1,1,1,1),mode='replicate'),3,stride=1).reshape(b,t,c,h,w).transpose(1,2)
    hi=x-low
    rms=hi.square().mean((1,3,4),keepdim=True).sqrt().clamp_min(1e-6)
    log=rms.log(); n=t//5*5
    cycles=log[:,:,:n].reshape(b,1,-1,5,1,1)
    phase=(cycles-cycles.mean(3,keepdim=True)).median(2).values
    phase=phase-phase.mean(2,keepdim=True)
    idx=torch.arange(t,device=x.device)%5
    gain=(-phase[:,:,idx]*strength).exp().clamp(.85,1.15)
    # Motion guard: attenuate corrections in locally changing regions.
    delta=(low[:,:,1:]-low[:,:,:-1]).square().mean(1,keepdim=True).sqrt()
    d=torch.cat([delta[:,:,:1],delta],2)
    scale=d.mean((3,4),keepdim=True).clamp_min(1e-6)
    guard=1-motion*(d/(d+scale))
    # Only spatial detail is changed; no temporal mixing or audio modification.
    y=x+hi*(gain-1)*guard*detail
    return y.to(z.dtype)

class BartH3LatentImprintOffline:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'vae': ('VAE',), 'latent_file': ('STRING', {'default':'BART_Long_Movie_30/latents/clip_00001.safetensors'}), 'strength': ('FLOAT', {'default':0.25,'min':0.,'max':1.,'step':0.05}), 'detail': ('FLOAT', {'default':1.,'min':0.,'max':1.,'step':0.05}), 'motion_protection': ('FLOAT', {'default':0.75,'min':0.,'max':1.,'step':0.05})}}
    RETURN_TYPES=('IMAGE',)
    RETURN_NAMES=('IMAGE',)
    FUNCTION='decode'
    CATEGORY='BART/Diagnostics'
    @classmethod
    def IS_CHANGED(cls, **kwargs): return float('nan')
    @torch.inference_mode()
    def decode(self, vae, latent_file, strength, detail, motion_protection):
        z=load_file(os.path.join(folder_paths.get_output_directory(),latent_file),device='cpu')['video']
        y=balance(z,strength,detail,motion_protection)
        frames=vae.decode(y).detach().cpu()
        if frames.ndim==5 and frames.shape[0]==1: frames=frames[0]
        if frames.ndim!=4 or frames.shape[-1]!=3: raise RuntimeError(f'Unexpected H3 decoded shape {frames.shape}')
        return (frames.float().clamp_(0,1),)
NODE_CLASS_MAPPINGS={'BartH3LatentImprintOffline':BartH3LatentImprintOffline}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3LatentImprintOffline':'H3 Triple Latent Imprint FIX30 𝘽𝘼𝙍𝙏'}
