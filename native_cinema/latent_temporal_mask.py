"""Experimental BART temporal anomaly gating directly on H3 video latents.

This is NOT SAM3 semantic segmentation and does not claim perceptual improvement.
It only dampens isolated temporal second-difference outliers in low-motion areas.
Audio is passed by identity, not decoded or altered.
"""
import copy


def temporal_mask_video(video, strength=0.12, threshold=2.5):
    import torch
    import torch.nn.functional as F
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError('BART latent mask: očekávám H3 video [B,24,T,H,W].')
    if not (0 <= strength <= 0.25 and 1 <= threshold <= 8):
        raise ValueError('BART latent mask: neplatné parametry.')
    if video.shape[2] < 3 or strength == 0:
        return video.clone(), torch.zeros((video.shape[0],1,video.shape[2],video.shape[3],video.shape[4]),device=video.device,dtype=video.dtype)
    if not torch.isfinite(video).all():
        raise ValueError('BART latent mask: latent obsahuje NaN/Inf.')
    with torch.no_grad():
        v=video.detach().float()
        p,c,n=v[:,:,:-2],v[:,:,1:-1],v[:,:,2:]
        interp=(p+n)*0.5
        deviation=(c-interp).square().mean(dim=1,keepdim=True).sqrt()
        motion=(p-n).square().mean(dim=1,keepdim=True).sqrt()*0.5
        # Per-frame adaptive robust scale, estimated from local spatial statistics.
        typical=deviation.flatten(3).median(dim=-1).values.unsqueeze(-1).unsqueeze(-1)
        scale=typical.clamp_min(1e-5)
        excess=((deviation/scale-threshold)/max(threshold,1)).clamp(0,1)
        still=(1.-motion/(motion+scale)).clamp(0,1)
        weights=(excess*still).clamp(0,1)
        # Avoid isolated per-pixel changes; no channel-dependent mask.
        b,_,t,h,w=weights.shape
        weights=F.avg_pool2d(weights.permute(0,2,1,3,4).reshape(b*t,1,h,w),3,1,1).reshape(b,t,1,h,w).permute(0,2,1,3,4)
        out=v.clone()
        out[:,:,1:-1]=c+(interp-c)*(strength*weights)
        mask=torch.zeros((v.shape[0],1,v.shape[2],v.shape[3],v.shape[4]),device=v.device,dtype=v.dtype)
        mask[:,:,1:-1]=weights
        return out.to(dtype=video.dtype),mask.to(dtype=video.dtype)


def correct_h3_latent(latent, strength=0.12, threshold=2.5):
    x=latent['samples']
    if not getattr(x,'is_nested',False) or not hasattr(x,'tensors'):
        raise ValueError('BART latent mask: nepodporovaný H3 AV obal; odmítám upravovat audio/video nesprávným převodem.')
    parts=x.tensors
    if len(parts)!=2 or parts[1].ndim not in (3,4) or parts[1].shape[1]!=32 or parts[0].shape[0]!=parts[1].shape[0]:
        raise ValueError('BART latent mask: očekávám oddělené části H3 video+audio.')
    video,mask=temporal_mask_video(parts[0],strength,threshold)
    y=copy.copy(x)
    y.tensors=[video,parts[1]]
    result=dict(latent,samples=y)
    return result,mask

class BartV31LatentTemporalMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'latent':('LATENT',),'strength':('FLOAT',{'default':0.12,'min':0,'max':0.25,'step':0.01}),'threshold':('FLOAT',{'default':2.5,'min':1,'max':8,'step':0.25})},'optional':{'owner':('STRING',{'default':''})}}
    RETURN_TYPES=('LATENT',)
    FUNCTION='run'
    CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,strength,threshold,owner=""):
        result,mask=correct_h3_latent(latent,strength,threshold)
        if owner: publish_preview(mask,strength,owner)
        return (result,)


def preview_payload(mask,strength):
    import io, base64
    import numpy as np
    from PIL import Image
    m=mask[0,0].detach().float().cpu().clamp(0,1)*strength
    a=m.numpy()
    stops=np.array([[17,24,39],[37,99,235],[22,163,74],[234,179,8],[220,38,38]],dtype=np.float32)
    frames=[]
    for frame in a:
        q=np.clip(frame/max(float(a.max()),1e-12),0,1)*4
        rgb=np.stack([np.interp(q,np.arange(5),stops[:,c]) for c in range(3)],axis=-1).astype(np.uint8)
        im=Image.fromarray(rgb); im=im.resize((320, max(1,round(320*im.height/im.width))), Image.Resampling.NEAREST); buf=io.BytesIO(); im.save(buf,format='PNG')
        frames.append(base64.b64encode(buf.getvalue()).decode('ascii'))
    return dict(frames=frames, coverage=float((m>0).float().mean())*100, mean=float(m.mean())*100, peak=float(m.max())*100)

def publish_preview(mask,strength,owner):
    try:
        from server import PromptServer
        instance=PromptServer.instance
        instance.send_sync('bart_v31_latent_mask',dict(node_id=str(owner),**preview_payload(mask,strength)),instance.client_id)
    except Exception as exc:
        import logging
        logging.warning('[BART latent preview] %s',exc)
