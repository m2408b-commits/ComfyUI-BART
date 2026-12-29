"""Opt-in, conservative final-domain seam pilot. Not a cross-model adapter."""
import copy
import json
from pathlib import Path
from . import engine as e
from .core import StateError


def config():
    p=Path(__file__).resolve().parents[1]/'bart_latent_continuity.json'
    d=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'enabled':False,'strength':0.12}
    if set(d)!={'enabled','strength'} or type(d['enabled']) is not bool or type(d['strength']) not in (int,float) or not 0<=d['strength']<=0.25:
        raise ValueError('BART latent continuity: invalid configuration')
    return d


def signature(settings,index):
    exact=settings.get('image_input_mode')=='EXACT_START' and (index==1 or settings.get('clip_mode_explicit',False))
    return dict(model=settings.get('start_frame_model') if exact else settings.get('model'), video_vae=settings.get('video_vae'), width=settings.get('width'), height=settings.get('height'), loras=settings.get('loras',[]), image_mode='EXACT_START' if exact else settings.get('image_input_mode','REFERENCE') if index==1 or settings.get('clip_mode_explicit') else 'REFERENCE')


def compatible(old,new):
    return isinstance(old,dict) and all(new.get(k) is not None for k in ('model','video_vae','width','height')) and old==new


def blend(video, previous, strength):
    import torch
    import torch.nn.functional as F
    if not 0<=strength<=0.25: raise ValueError('invalid strength')
    if video.ndim!=5 or previous.ndim!=5 or video.shape[1]!=24 or previous.shape[1]!=24 or video.shape[:2]!=previous.shape[:2] or video.shape[-2:]!=previous.shape[-2:] or min(video.shape[2],previous.shape[2])<3 or not video.is_floating_point() or not previous.is_floating_point():
        return video,0.,'SHAPE'
    if strength==0:return video,0.,'DISABLED'
    with torch.no_grad():
        n_seam=min(5,video.shape[2]-1)
        x=video[:,:,:n_seam].float()
        p=previous[:,:,-1:].to(device=x.device,dtype=x.dtype)
        if not torch.isfinite(x).all() or not torch.isfinite(p).all():return video,0.,'NONFINITE'
        def low(z):
            b,c,t,h,w=z.shape
            return F.avg_pool2d(z.transpose(1,2).reshape(b*t,c,h,w),3,1,1,count_include_pad=False).reshape(b,t,c,h,w).transpose(1,2)
        xl,pl=low(x),low(p); xh,ph=x-xl,p-pl
        def rms(z):return z.square().mean(1,keepdim=True).sqrt()
        # Part A: 4-gate HF detail restoration on opening frames (0..3)
        drift=rms(xl-pl)/(rms(xl)+rms(pl)).clamp_min(.05)
        cos=(xh*ph).sum(1,keepdim=True)/(xh.square().sum(1,keepdim=True).sqrt()*ph.square().sum(1,keepdim=True).sqrt()).clamp_min(1e-8)
        loss=(1-rms(xh)/rms(ph).clamp_min(.02)).clamp(0,1)
        motion=rms(x-x[:,:,:1])/(rms(x)+rms(x[:,:,:1])).clamp_min(.05)
        hf_gate=(1-drift/.18).clamp(0,1)*((cos-.82)/.18).clamp(0,1)*loss*(1-motion/.18).clamp(0,1)
        hf_taper=torch.tensor([.35,1.,.65,.30,0.][:n_seam],device=x.device).view(1,1,-1,1,1)
        delta_hf=(ph-xh)*hf_gate*hf_taper*strength
        # Part B: Background-weighted per-channel exposure/color moment alignment (zero ghosting on moving objects)
        bg_weight=(1-drift/.28).clamp(0,1)*(1-motion/.25).clamp(0,1)
        bg_sum=bg_weight.sum(dim=(3,4),keepdim=True).clamp_min(1.)
        bg_frac=bg_weight.mean(dim=(3,4),keepdim=True)
        valid_seam=((bg_frac-.25)/.25).clamp(0,1)
        p_mean=(pl*bg_weight[:,:,:1]).sum(dim=(3,4),keepdim=True)/bg_sum[:,:,:1]
        x_mean=(xl*bg_weight).sum(dim=(3,4),keepdim=True)/bg_sum
        p_std=(((pl-p_mean)**2*bg_weight[:,:,:1]).sum(dim=(3,4),keepdim=True)/bg_sum[:,:,:1]).sqrt().clamp_min(.05)
        x_std=(((xl-x_mean)**2*bg_weight).sum(dim=(3,4),keepdim=True)/bg_sum).sqrt().clamp_min(.05)
        lf_taper=torch.tensor([.85,.65,.42,.22,.08][:n_seam],device=x.device).view(1,1,-1,1,1)
        gain=(p_std/x_std).clamp(.92,1.08)
        aligned_xl=(xl-x_mean)*gain+p_mean
        lf_strength=min(.85,strength*5.)
        delta_lf=(aligned_xl-xl)*lf_taper*valid_seam*lf_strength*bg_weight
        delta=delta_hf+delta_lf
        # Per-frame relative RMS cap, independent of resolution.
        cap=.045*x.square().mean((1,3,4),keepdim=True).sqrt()
        delta=delta*(cap/delta.square().mean((1,3,4),keepdim=True).sqrt().clamp_min(1e-9)).clamp(max=1)
        out=video.clone();out[:,:,:n_seam]=(x+delta).to(video.dtype)
        if not torch.isfinite(out).all():return video,0.,'NONFINITE_OUTPUT'
        return out,float((out[:,:,:n_seam].float()-x).square().mean().sqrt()),'APPLIED' if not torch.equal(out,video) else 'GATED'


class BartLatentContinuity:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'project':('STRING',),'revision':('INT',),'strength':('FLOAT',{'default':.12,'min':0,'max':.25})}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,project,revision,strength):
        p=e.project_at(project); state=p.read(); ctx=p.context()
        if ctx['revision']!=revision or state['revision']!=revision or state['pending']:raise StateError('BART latent continuity: stale candidate')
        def skip(reason):
            print('[BART LATENT CONTINUITY] SKIP '+reason,flush=True);return (latent,)
        if not state['approved']:return skip('FIRST_CLIP')
        if ctx['settings'].get('motion')!='VIDEO_REF':return skip('NO_CONTINUITY')
        prev=state['approved'][-1]
        if not compatible(prev.get('latent_signature'),signature(ctx['settings'],ctx['index'])):return skip('UNVERIFIED_MODEL_OR_VAE')
        x=latent.get('samples'); parts=getattr(x,'tensors',None)
        if not getattr(x,'is_nested',False) or parts is None or len(parts)!=2:return skip('AV_LAYOUT')
        old=e.unpack(p.get(prev['objects']['latent']))
        if 'video' not in old:return skip('NO_VIDEO_LATENT')
        try:
            from .h3_math_accel import _emit_module_phase as _emit_mod
            _emit_mod('latent_continuity_enabled', 'running')
        except Exception:
            _emit_mod = None
        v,delta,status=blend(parts[0],old['video'],strength)
        if _emit_mod is not None:
            _emit_mod('latent_continuity_enabled', 'done')
        print(f'[BART LATENT CONTINUITY] {status} clip={ctx["index"]} delta_rms={delta:.8f}',flush=True)
        if status!='APPLIED':return (latent,)
        y=copy.copy(x);y.tensors=[v,parts[1]]
        return (dict(latent,samples=y),)
