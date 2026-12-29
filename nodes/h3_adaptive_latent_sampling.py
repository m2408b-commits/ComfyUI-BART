"""Experimental FIX31 sampler-proxy latent conditioner for MiniMax H3.
This is NOT a true internal sampler rewrite. It operates on a saved final H3 latent
and applies a sigma-inspired adaptive correction before VAE decode.
"""
import os
import torch
import torch.nn.functional as F
import folder_paths
from safetensors.torch import load_file


def _gaussian1d(n, sigma, device):
    x=torch.arange(n, device=device, dtype=torch.float32)-(n-1)/2
    g=torch.exp(-(x*x)/(2*sigma*sigma))
    return g/g.max().clamp_min(1e-6)


def adaptive_condition(z, strength=0.3, detail=1.0, motion=0.75, sigma_focus=0.55, phase_mix=0.65):
    x=z.float()
    if strength == 0:
        return z.clone()
    if x.ndim != 5 or x.shape[1] != 24 or x.shape[2] < 10:
        raise ValueError('Expected H3 latent [B,24,T,H,W]')
    b,c,t,h,w=x.shape
    flat=x.transpose(1,2).reshape(b*t,c,h,w)
    # three-band split: low / mid-high proxy details
    low=F.avg_pool2d(F.pad(flat,(2,2,2,2),mode='replicate'),5,stride=1).reshape(b,t,c,h,w).transpose(1,2)
    mid=F.avg_pool2d(F.pad(flat,(1,1,1,1),mode='replicate'),3,stride=1).reshape(b,t,c,h,w).transpose(1,2)
    hi=x-mid
    band=mid-low
    # estimate 5-phase imbalance in detail energy (observed in diagnostics)
    det=(0.65*hi + 0.35*band)
    e=det.square().mean((1,3,4),keepdim=True).sqrt().clamp_min(1e-6)
    le=e.log()
    n=t//5*5
    cycles=le[:,:,:n].reshape(b,1,-1,5,1,1)
    phase=(cycles-cycles.mean(3,keepdim=True)).mean(2)
    phase=phase-phase.mean(2,keepdim=True)
    idx=(torch.arange(t,device=x.device)%5)
    phase_term=phase[:,:,idx]
    # sigma-inspired temporal envelope: stronger near center, weaker at ends
    env=_gaussian1d(t, max(0.8, t*sigma_focus*0.35), x.device).view(1,1,t,1,1)
    env=(env-env.min())/(env.max()-env.min()+1e-6)
    env=0.2 + 0.8*env
    # motion guard from low-frequency temporal changes
    delta=(low[:,:,1:]-low[:,:,:-1]).square().mean(1,keepdim=True).sqrt()
    delta=torch.cat([delta[:,:,:1],delta],2)
    scale=delta.mean((3,4),keepdim=True).clamp_min(1e-6)
    guard=1-motion*(delta/(delta+scale))
    guard=guard.clamp(0.05,1.0)
    # local confidence: only push unstable detail regions
    local=(det.abs().mean(1,keepdim=True))
    q=local.mean((3,4),keepdim=True)
    local_conf=(local/(local+q.clamp_min(1e-6))).clamp(0.15,1.0)
    gain=(-phase_term*strength*env).exp().clamp(0.80,1.20)
    corr=(gain-1.0)*guard*local_conf
    y=x + det*corr*(0.35 + 0.65*detail)
    # conservative phase remix of detail residuals to reduce periodic pumping
    if phase_mix > 0:
        phases=[]
        for p in range(5):
            sel=det[:,:,p::5]
            phases.append(sel.mean(2,keepdim=True) if sel.shape[2] else torch.zeros((b,c,1,h,w),device=x.device,dtype=x.dtype))
        out=y.clone()
        for ti in range(t):
            p=ti%5
            out[:,:,ti:ti+1] += (phases[p]-det[:,:,ti:ti+1])*phase_mix*strength*0.10*guard[:,:,ti:ti+1]
        y=out
    return y.to(z.dtype)


class BartH3AdaptiveLatentSamplingOffline:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'vae': ('VAE',),
            'latent_file': ('STRING', {'default':'BART_Long_Movie_30/latents/clip_00001.safetensors'}),
            'strength': ('FLOAT', {'default':0.30,'min':0.0,'max':1.0,'step':0.05}),
            'detail_preservation': ('FLOAT', {'default':1.00,'min':0.0,'max':1.0,'step':0.05}),
            'motion_protection': ('FLOAT', {'default':0.75,'min':0.0,'max':1.0,'step':0.05}),
            'sigma_focus': ('FLOAT', {'default':0.55,'min':0.10,'max':1.00,'step':0.05}),
            'phase_mix': ('FLOAT', {'default':0.65,'min':0.0,'max':1.0,'step':0.05}),
        }}
    RETURN_TYPES=('IMAGE',)
    RETURN_NAMES=('IMAGE',)
    FUNCTION='decode'
    CATEGORY='BART/Diagnostics'
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')
    @torch.inference_mode()
    def decode(self, vae, latent_file, strength, detail_preservation, motion_protection, sigma_focus, phase_mix):
        path=os.path.join(folder_paths.get_output_directory(), latent_file)
        data=load_file(path, device='cpu')
        z=data['video']
        y=adaptive_condition(z, strength, detail_preservation, motion_protection, sigma_focus, phase_mix)
        frames=vae.decode(y).detach().cpu()
        if frames.ndim==5 and frames.shape[0]==1:
            frames=frames[0]
        if frames.ndim!=4 or frames.shape[-1]!=3:
            raise RuntimeError(f'Unexpected H3 decoded shape {frames.shape}')
        return (frames.float().clamp_(0,1),)

NODE_CLASS_MAPPINGS={'BartH3AdaptiveLatentSamplingOffline': BartH3AdaptiveLatentSamplingOffline}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3AdaptiveLatentSamplingOffline': 'H3 Adaptive Latent Sampling FIX31 𝘽𝘼𝙍𝙏'}
