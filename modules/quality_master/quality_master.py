"""Experimental quality-first H3 reference correction. No model acceleration."""
import gc
import hashlib
import json
import uuid
import logging
import math
import os
from pathlib import Path
import tempfile
from collections import OrderedDict
import torch
import torch.nn.functional as F

LOG = logging.getLogger('BART.QualityMaster')
_RAM = OrderedDict()


def blur(x,k=3):
    return F.avg_pool2d(x,k,stride=1,padding=k//2,count_include_pad=False)


def video_view(x, shapes):
    if not torch.is_tensor(x) or not shapes or len(shapes)!=2:
        return None
    a,b=shapes
    if len(a)!=5 or a[1]!=24 or len(b)!=4 or tuple(b[1:3])!=(32,2): return None
    if x.ndim!=3 or x.shape[1]!=1 or a[0]!=x.shape[0] or b[0]!=x.shape[0]: return None
    if x.shape[-1]!=math.prod(a[1:])+math.prod(b[1:]): return None
    return x[..., :math.prod(a[1:])].reshape(tuple(a))


def align(x,h,w):
    if x.shape[-2:]==(h,w): return x
    if h<=x.shape[-2] and w<=x.shape[-1]: return F.interpolate(x,(h,w),mode='area')
    return F.interpolate(x,(h,w),mode='bilinear',align_corners=False)


def metrics(x):
    x=x.float(); lo=blur(x); mid=lo-blur(x,5)
    rms=lambda y:y.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-5)
    return (x.mean((-2,-1),keepdim=True),x.std((-2,-1),unbiased=False,keepdim=True).clamp_min(1e-5),rms(x-lo),rms(mid))


def distance(a,b):
    # Heuristic distance, NOT an image-quality score or identity recognition.
    return ((a[0]-b[0]).abs()/b[1]).mean()+.5*(a[1]/b[1]).log().abs().mean()+.5*(a[2]/b[2]).log().abs().mean()


MEMORY_VERSION = 35


def memory_identity(prompt, node_id, project, prefix, digest, base, fmt):
    """Fingerprint only model/VAE ancestry, not prompts, seeds or clip controls.
    No weight loading or hashing of multi-GB weights. Unknown ancestry isolates memory.
    """
    from ..director import resolve
    import folder_paths
    if not isinstance(prompt, dict):
        return None
    seen_model = False
    def file_id(path):
        p=Path(path).resolve(); st=p.stat()
        return [str(p),st.st_size,st.st_mtime_ns]
    def walk(link, active):
        nonlocal seen_model
        if not (isinstance(link,list) and len(link)==2 and str(link[0]) in prompt and isinstance(link[1],int)):
            raise ValueError('missing model/VAE ancestry')
        k=str(link[0]); n=prompt[k]; typ=n['class_type']; ins=n.get('inputs',{})
        if k in active: raise ValueError('cyclic ancestry')
        active=active|{k}
        # Preview passes through the model; preview settings must not fragment memory.
        if typ=='BartLiveVideoPreview': return walk(ins['model'],active)
        facts={}
        if typ=='BartH3DirectorConsole':
            _,path=resolve(ins['model_key']);facts['weights']=file_id(path);seen_model=True
        elif typ in ('UNETLoader','CheckpointLoaderSimple','CheckpointLoader'):
            name=ins.get('unet_name') or ins.get('ckpt_name');folder='diffusion_models' if 'unet_name' in ins else 'checkpoints'
            facts['weights']=file_id(folder_paths.get_full_path(folder,name));seen_model=True
        elif typ=='VAELoader':
            facts['vae']=file_id(folder_paths.get_full_path('vae',ins['vae_name']))
        elif typ=='BartH3LoraStack':
            settings=json.loads(ins['settings']); enabled=bool(settings.get('enabled'))
            loras=[v for v in settings.get('loras',[]) if v.get('enabled') and v.get('name')] if enabled else []
            facts['loras']=[(v,file_id(folder_paths.get_full_path('loras',v['name']))) for v in loras]
            # Disabled LoRAs do not affect MODEL.
            ins={k:v for k,v in ins.items() if k not in ('settings','clip')}
        elif typ in ('LoraLoader','LoraLoaderModelOnly'):
            facts['lora']=file_id(folder_paths.get_full_path('loras',ins['lora_name']))
        def val(v):
            if isinstance(v,list) and len(v)==2 and str(v[0]) in prompt and isinstance(v[1],int):return walk(v,active)
            if isinstance(v,dict):return {k:val(x) for k,x in v.items()}
            if isinstance(v,list):return [val(x) for x in v]
            return v
        return [typ,link[1],facts,{k:val(v) for k,v in sorted(ins.items())}]
    try:
        ins=prompt[str(node_id)]['inputs']
        graph=[walk(ins['model'],set()),walk(ins['vae'],set())]
        if not seen_model:raise ValueError('unrecognized model loader')
        payload=[MEMORY_VERSION,project,prefix,digest,type(base).__name__,type(fmt).__name__,graph]
        return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    except Exception as exc:
        LOG.warning('BART TLM35: model identity unavailable; previous memory isolated: %s',exc)
        return None


def _state_path(folder,key,clip):
    return Path(folder)/key/f'clip_{int(clip):02d}.pt'


def load_state(key, clip, folder=None):
    # Existing caller API: clip denotes the requested successor.
    source=int(clip)-1
    if source<1:return None
    try:
        if folder is not None:
            path=_state_path(folder,key,source)
            if not path.is_file() or path.stat().st_size>128*1024*1024:return None
            state=torch.load(path,map_location='cpu',weights_only=True)
        else: state=_RAM.get((key,source))
        if not isinstance(state,dict) or state.get('clip')!=source or state.get('version')!=MEMORY_VERSION or state.get('key')!=key:return None
        for name,ndim in [('quality',4),('tail',5),('quality_candidate',4)]:
            v=state.get(name)
            if v is None:
                if name=='tail':return None
                continue
            if not torch.is_tensor(v) or v.ndim!=ndim or v.shape[0]!=1 or v.shape[1]!=24 or not torch.isfinite(v).all():return None
            if any(d<1 for d in v.shape):return None
        if state['tail'].shape[2]>6:return None
        if any(state.get(n) is not None and state[n].shape[-2:]!=state['tail'].shape[-2:] for n in ('quality','quality_candidate')):return None
        return state
    except Exception as e:
        LOG.warning('BART TLM35 memory read skipped: %s',e);return None


def save_state(key,state,folder=None):
    state=dict(state,version=MEMORY_VERSION,key=key)
    clip=int(state['clip'])
    if not 1<=clip<=30:raise ValueError('invalid clip')
    if folder is None:
        slot=(key,clip);_RAM[slot]=state;_RAM.move_to_end(slot)
        while len(_RAM)>30:_RAM.popitem(last=False)
        return
    path=_state_path(folder,key,clip);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='bart_',suffix='.tmp',dir=path.parent);os.close(fd)
    try:
        torch.save(state,tmp);os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


@torch.no_grad()
def build_state(video,master,previous,clip,latent_format=None, candidate_start=1, adaptive=False):
    # MASTER and QUALITY in model space; TAIL in original VAE latent space.
    if video.ndim!=5 or video.shape[0]!=1 or video.shape[1]!=24 or video.shape[2]<1:return None
    t=video.shape[2]
    tail=video[:,:,-min(6,t):].detach().to('cpu',copy=True).contiguous()
    if not torch.isfinite(tail).all():return None
    target=metrics(align(master.detach().float().cpu(),*video.shape[-2:]))
    # Sample up to 12 interior/tail positions, avoid the reference-only first slice.
    start=min(max(1,int(candidate_start)),t-1)
    indices=list(range(start,t)) if adaptive else sorted(set(round(i) for i in torch.linspace(start,t-1,min(12,max(1,t-start))).tolist()))
    candidates=[]
    for i in indices:
        v=video[:,:,i:i+1].detach().float().to('cpu',copy=True)
        v=latent_format.process_in(v) if latent_format is not None else v
        v=v.squeeze(2)
        if torch.isfinite(v).all():candidates.append((i,v,metrics(v)))
    best=None; best_score=float('inf'); best_idx=None
    ranked=[]
    # Robust consensus across the clip; penalize outliers as well as drift from MASTER.
    if candidates:
        consensus=tuple(torch.stack([c[2][j] for c in candidates]).median(0).values for j in range(4))
        for pos,(i,v,m) in enumerate(candidates):
            ref_d=float(distance(m,target));coherence=float(distance(m,consensus))
            score=.65*ref_d+.35*coherence
            if adaptive:
                neighbors=[candidates[j][2] for j in (pos-1,pos+1) if 0<=j<len(candidates) and abs(candidates[j][0]-i)==1]
                instability=sum(float(distance(m,n)) for n in neighbors)/len(neighbors) if neighbors else coherence
                detail_ratio=(m[2]/consensus[2]).log()
                softness=float((-detail_ratio).clamp_min(0).mean())
                excess=float((detail_ratio-.25).clamp_min(0).mean())
                score=.50*ref_d+.25*coherence+.15*instability+.10*(softness+excess)
            if math.isfinite(score):
                ranked.append((score,ref_d,i,v))
            if math.isfinite(score) and ref_d<.8 and score<best_score:
                best_score=score;best=v.contiguous().clone();best_idx=i
    state=dict(clip=clip,quality=best,tail=tail,score=best_score if best is not None else None,quality_index=best_idx)
    if ranked:
        score,ref_d,i,v=min(ranked,key=lambda a:a[0])
        state.update(quality_candidate=v.contiguous().clone(),candidate_index=i,candidate_score=score,candidate_distance=ref_d)
    if adaptive:
        state["selection_version"]=38
        LOG.info("BART TLM38 selection: clip=%s candidates=%s selected=%s score=%s",clip,len(candidates),state.get("candidate_index"),state.get("candidate_score"))
    return state


@torch.no_grad()
def correct(video,master,previous,latent_format,marks,color,detail,spatial,tail_boost,chunk,protect,blend,temporal):
    # Full AV tensor is cloned by caller; only unprotected video slices are edited.
    b,c,t,h,w=video.shape
    ref=align(master.to(video.device,dtype=torch.float32),h,w)
    target=metrics(ref); low_ref=blur(ref)
    targets=list(target)
    if previous and blend>0 and previous['tail'].shape[-2:]==(h,w):
        qm=previous.get('quality'); tm=previous.get('tail')
        for mem,weight in [(qm,blend*.7),(tm,blend*.3)]:
            if mem is None:continue
            if mem.ndim==5:
                mem=latent_format.process_in(mem) if latent_format is not None else mem
                mem=mem.permute(0,2,1,3,4).reshape(-1,c,*mem.shape[-2:])
            m=metrics(align(mem.float().to(video.device),h,w));m=tuple(x.mean(0,keepdim=True) for x in m)
            gate=(1-distance(m,target)/.8).clamp(0,1)*weight
            for i in range(4):targets[i]=targets[i]+gate*(m[i]-target[i])
    mu,sd,fine,mid=targets
    # Distinct phases, with a conservative bounded combined update for very short schedules.
    weights={25:(.25,.10,.65),50:(1.,.25,.25),75:(.35,1.,.10),100:(.10,.65,0.)}
    wc,wd,ws=[max(weights[p][k] for p in marks) for k in range(3)]
    last=None; ratios=[]
    for i in range(min(protect,t),t):
        v=video[:,:,i].float(); vm,vs,ve,me=metrics(v)
        low=blur(v); hp=v-low; middle=low-blur(v,5)
        # Detect a large distribution shift; not a semantic scene detector.
        scene=(1-((vm-mu).abs()/sd).mean(1,keepdim=True)/2.0).clamp(0,1)
        fine_gain=(fine/ve-1).clamp(0,.8);mid_gain=(mid/me-1).clamp(0,.8)
        if last is not None and temporal:
            fine_gain=.65*fine_gain+.35*last[0];mid_gain=.65*mid_gain+.35*last[1]
        last=(fine_gain,mid_gain)
        delta=wc*color*((mu-vm).clamp(-.4*vs,.4*vs)+(sd/vs-1).clamp(-.15,.15)*(v-vm))*scene
        delta+=wd*detail*(fine_gain*hp.clamp(-2.5*ve,2.5*ve)+.4*mid_gain*middle.clamp(-2.5*me,2.5*me))*scene
        if spatial>0 and ws>0:
            cos=F.cosine_similarity((low-vm)/vs,(low_ref-target[0])/target[1],dim=1,eps=1e-5).unsqueeze(1)
            mask=((cos-.88)/.12).clamp(0,1).square()
            delta+=ws*spatial*mask*(ref-v).clamp(-.35*vs,.35*vs)*scene
        strength=1+tail_boost*i/max(t-1,1)
        delta=(delta*strength).clamp(-.12*vs,.12*vs)
        result=torch.where(torch.isfinite(delta),v+delta,v).to(video.dtype)
        video[:,:,i].copy_(result)
        ratios.append((ve/fine).mean().detach())
    # Aggregate once per pulse rather than synchronizing each frame.
    return float(torch.stack(ratios).mean().cpu()) if ratios else None


def memory_snapshot(device):
    out={}
    try:
        import psutil
        vm=psutil.virtual_memory();out.update(ram_used=vm.total-vm.available,ram_total=vm.total)
    except (ImportError,OSError):pass
    if device is not None and torch.device(device).type=='cuda' and torch.cuda.is_available():
        try:
            free,total=torch.cuda.mem_get_info(device);out.update(vram_used=total-free,vram_total=total,allocated=torch.cuda.memory_allocated(device),reserved=torch.cuda.memory_reserved(device))
        except RuntimeError:pass
    return out


def cleanup(device,enabled,strength,ram,vram,end=False):
    # No unloading, tensor deletion, precision changes, sampler skipping or context trimming.
    before=memory_snapshot(device); actions=[]
    if enabled and strength>0:
        pressure=before.get('vram_used',0)/max(1,before.get('vram_total',1))
        threshold=1-.22*strength/100
        if ram and (end or before.get('ram_used',0)/max(1,before.get('ram_total',1))>=threshold):
            gc.collect();actions.append('GC')
        if vram and before.get('reserved',0)>before.get('allocated',0) and (end or pressure>=threshold):
            with torch.cuda.device(device):torch.cuda.empty_cache()
            actions.append('CUDA cache')
    after=memory_snapshot(device)
    after.update(actions=actions,released=max(0,before.get('reserved',0)-after.get('reserved',0)))
    return after


@torch.no_grad()
def reference_safe_finish(result,shapes,master,latent_format,color,detail,protect,previous=None,blend=0.):
    """Small, late color/detail adjustment; preserve audio, prefix and input tensor."""
    original=video_view(result,shapes)
    if original is None or latent_format is None or protect>=original.shape[2]:return result,None
    if not callable(getattr(latent_format,'process_out',None)):return result,None
    # Only bounded statistical correction; no spatial copying or temporal blending.
    output=result.clone();video=video_view(output,shapes);ratios=[]
    for i in range(protect,video.shape[2]):
        src=original[:,:,i:i+1]
        v=latent_format.process_in(src.float().clone())
        if v.shape!=src.shape or not torch.isfinite(v).all():return result,None
        before=v.clone()
        ratio=correct(v,master,previous,latent_format,[50,75],min(.025,color*.25),min(.06,detail*.25),0.,0.,1,0,blend,False)
        sd=before.std((-2,-1),unbiased=False,keepdim=True).clamp_min(1e-4)
        v=before+(v-before).clamp(-.025*sd,.025*sd)
        if torch.equal(v,before):continue
        converted=latent_format.process_out(v)
        if converted.shape!=src.shape or not torch.isfinite(converted).all():return result,None
        # Convert only the delta to avoid round-trip drift on native output.
        baseline=latent_format.process_out(before)
        updated=src.float()+(converted-baseline)
        if not torch.isfinite(updated).all():return result,None
        video[:,:,i:i+1].copy_(updated.to(src.dtype))
        if ratio is not None:ratios.append(ratio)
    return (output if not torch.equal(output,result) else result), (sum(ratios)/len(ratios) if ratios else None)


@torch.no_grad()
def recover_quality_from_tail(previous, master, latent_format):
    """Explicit fallback, not a validated QUALITY snapshot. Do not overwrite disk memory."""
    tail=previous['tail'].detach().float().cpu()
    if latent_format is not None:
        tail=latent_format.process_in(tail)
    target=metrics(align(master.detach().float().cpu(),*tail.shape[-2:]))
    candidates=[]
    for i in range(tail.shape[2]):
        v=tail[:,:,i].contiguous()
        if torch.isfinite(v).all():
            d=float(distance(metrics(v),target))
            if math.isfinite(d): candidates.append((d,i,v))
    if not candidates: raise ValueError('No finite TAIL candidate for QUALITY recovery')
    score,i,v=min(candidates,key=lambda x:x[0])
    return dict(previous,quality=v.clone(),quality_origin='tail_fallback',quality_tail_index=i,quality_recovery_distance=score)


@torch.no_grad()
def imprint_noise(noise, shapes, master, previous, latent_format, strength, protect):
    """One-shot spatial imprint; preserve per-channel/slice noise mean and RMS.
    Not a Gaussianity guarantee. Never modify original or audio payload.
    """
    v=video_view(noise,shapes)
    if v is None: raise ValueError(f"Unsupported packed noise: shape={getattr(noise, 'shape', None)}, latent_shapes={shapes}")
    if v.shape[0]!=1: raise ValueError(f"Unsupported batch: {v.shape[0]}")
    if not 0 < strength <= .5: raise ValueError(f"Invalid strength: {strength}")
    if previous is None: raise ValueError("Missing previous memory")
    b,c,t,h,w=v.shape; start=max(1,int(protect))
    if start>=t: raise ValueError(f'Protected slices cover entire video: {start}/{t}')
    if previous.get('tail') is None: raise ValueError('TAIL missing')
    if previous['tail'].shape[-2:]!=(h,w): raise ValueError(f"TAIL size {previous['tail'].shape[-2:]} != {(h,w)}")
    if previous.get('quality') is None: raise ValueError('QUALITY missing in source and earlier compatible clips')
    def unit(a):
        a=a.float(); a=a-a.mean((-2,-1),keepdim=True)
        return a/a.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-6)
    def band(a):
        a=align(a.detach().float().cpu(),h,w)
        return unit(blur(a,3)-blur(a,7))
    m=band(master); q=band(previous['quality'])
    tail=previous['tail'].detach().float().cpu()
    tail=latent_format.process_in(tail) if latent_format is not None else tail
    p=band(tail[:,:,-1]); out=noise.clone(); target=video_view(out,shapes)
    for i in range(start,t):
        # Tail fades; static spatial imprint also fades to avoid locking movement.
        u=(i-start)/max(1,t-start-1); fade=(1-u)**2
        a=float(strength)*fade
        if a==0:continue
        template=unit(.30*m+.40*q+.30*(1-u)*p).to(v.device)
        x=v[:,:,i].float(); mu=x.mean((-2,-1),keepdim=True); sd=x.std((-2,-1),unbiased=False,keepdim=True)
        if not torch.isfinite(sd).all(): raise ValueError(f"Nonfinite noise at slice {i}")
        if (sd<1e-6).any(): raise ValueError(f"Zero/low noise variance at slice {i}, channels={int((sd<1e-6).sum())}, min_std={float(sd.min())}")
        z=(x-mu)/sd
        # Orthogonalize imprint against existing noise before variance-preserving mix.
        template=unit(template-(template*z).mean((-2,-1),keepdim=True)*z)
        y=unit((1-a*a)**.5*z+a*template)*sd+mu
        if not torch.isfinite(y).all(): raise ValueError(f"Nonfinite imprint at slice {i}")
        target[:,:,i].copy_(y.to(v.dtype))
    delta=(target.float()-v.float()).square().mean().sqrt().item()
    if not math.isfinite(delta) or delta<=0: raise ValueError(f"No measurable noise change: {delta}")
    return out,delta


@torch.no_grad()
def xray_noise(noise, shapes, master, previous, latent_format, strength, protect):
    """One-shot spatial power-spectrum imprint; no source phase or spatial template.
    Preserve original DC, out-of-band coefficients and in-band energy (FP32).
    """
    v = video_view(noise, shapes)
    if v is None or v.shape[0] != 1:
        raise ValueError('X-RAY: unsupported packed H3 noise')
    if strength == 0:
        return noise, 0.0
    if not 0 < strength <= .10 + 1e-8:
        raise ValueError('X-RAY V1: Míchání paměti must be 0.00–0.10')
    if not previous or previous.get('tail') is None:
        raise ValueError('X-RAY: compatible TAIL missing')
    b,c,t,h,w = v.shape
    start = max(7, int(protect))
    if start >= t:
        raise ValueError('X-RAY: no unprotected video slices')
    device = torch.device('cpu') # avoid extra CUDA pressure during model load
    fy = torch.fft.fftfreq(h, device=device)[:,None]
    fx = torch.fft.fftfreq(w, device=device)[None,:]
    r = (fy.square()+fx.square()).sqrt()
    mask = (r >= .12) & (r <= .42)
    taper = ((r-.12)/.04).clamp(0,1)*((.42-r)/.04).clamp(0,1)
    def spectrum(a):
        a = a.detach().to(device=device,dtype=torch.float32)
        if a.ndim == 5:
            a = a.transpose(1,2).reshape(-1,c,*a.shape[-2:])
        if a.ndim != 4 or a.shape[1] != c or not torch.isfinite(a).all():
            raise ValueError('X-RAY: invalid source tensor')
        a = align(a,h,w)
        p = torch.fft.fft2(a).abs().square().mean(0)
        # Smooth power on the periodic frequency plane; keep conjugate symmetry.
        p = F.avg_pool2d(F.pad(p[None],(2,2,2,2),mode='circular'),5,stride=1)[0]
        ref = p[:,mask].mean(-1,keepdim=True).clamp_min(1e-12)
        return (p.clamp_min(1e-12)/ref[:,:,None]).log().clamp(-1,1)
    tail = previous['tail'].detach().float().cpu()
    if tail.shape[-2:] != (h,w):
        raise ValueError('X-RAY: incompatible TAIL resolution')
    if latent_format is not None:
        tail = latent_format.process_in(tail)
    m,p = spectrum(master),spectrum(tail)
    quality = previous.get('quality')
    if quality is None:
        LOG.warning('BART X-RAY V1: QUALITY missing; MASTER + TAIL only, no synthetic QUALITY')
        profile = .5*m+.5*p
    else:
        profile = .30*m+.40*spectrum(quality)+.30*p
    profile = (profile*taper)[None]
    out = noise.clone()
    target = video_view(out,shapes)
    sumsq = 0.0
    for i in range(start,t):
        x = v[:,:,i].detach().float().cpu()
        if not torch.isfinite(x).all(): raise ValueError('X-RAY: nonfinite noise')
        f = torch.fft.fft2(x)
        fade = 1-.75*(i-start)/max(1,t-start-1)
        gain = torch.exp(float(strength)*fade*profile)
        band = f[...,mask]
        changed = band*gain[...,mask]
        e0 = band.abs().square().sum(-1,keepdim=True)
        e1 = changed.abs().square().sum(-1,keepdim=True)
        changed = changed*torch.where(e0>0,(e0/e1.clamp_min(1e-20)).sqrt(),torch.ones_like(e0))
        f[...,mask] = changed
        y = torch.fft.ifft2(f).real.to(device=v.device,dtype=v.dtype)
        if not torch.isfinite(y).all(): raise ValueError('X-RAY: nonfinite result')
        target[:,:,i].copy_(y)
        sumsq += float((y.float()-v[:,:,i].float()).square().sum())
    delta = math.sqrt(sumsq/v.numel())
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError('X-RAY: no measurable noise change')
    LOG.info('BART X-RAY V1: protected=%s band=0.12..0.42 quality=%s',start,quality is not None)
    return out,delta


@torch.no_grad()
def memory36_target(master, previous, latent_format, h, w):
    """Model-space texture statistics only, no spatial or temporal copying."""
    ref=metrics(align(master.float().cpu(),h,w))
    weighted=[(ref,.50)]
    quality=previous.get('quality')
    origin='accepted'
    if quality is None:
        quality=previous.get('quality_candidate');origin='candidate'
    if quality is not None:
        q=metrics(align(quality.float().cpu(),h,w))
        d=float(distance(q,ref))
        confidence=math.exp(-max(0.,d)) if math.isfinite(d) else 0.
        weighted.append((q,.35*confidence*(.5 if origin=='candidate' else 1.)))
    else:origin='missing'
    tail=previous['tail'].float().cpu()
    if latent_format is not None:tail=latent_format.process_in(tail)
    if not torch.isfinite(tail).all():raise ValueError('Nonfinite TAIL model latent')
    tail=tail.permute(0,2,1,3,4).reshape(-1,24,*tail.shape[-2:])
    tm=tuple(v.median(0,keepdim=True).values for v in metrics(align(tail,h,w)))
    d=float(distance(tm,ref)); weighted.append((tm,.15*math.exp(-max(0.,d)) if math.isfinite(d) else 0.))
    den=sum(wt for _,wt in weighted)
    # Geometric mean of positive per-channel texture energies.
    targets=tuple(sum(wt*m[j].log() for m,wt in weighted)/den for j in (2,3))
    return tuple(v.exp().contiguous() for v in targets),origin

@torch.no_grad()
def memory36_correct(packed, shapes, targets, protect, strength):
    """Bounded mid/late x0 texture correction, no changes to noise or audio."""
    original=video_view(packed,shapes)
    if original is None:raise ValueError('Unsupported packed H3 AV x0')
    if strength<=0 or protect>=original.shape[2]:return packed,0.
    out=packed.clone();video=video_view(out,shapes)
    fine,mid=(v.to(device=video.device,dtype=torch.float32) for v in targets)
    # 2% RMS per-channel per-slice maximum, with a two-slice fade-in.
    alpha=min(float(strength),.25)
    deltas=[]
    for i in range(protect,video.shape[2]):
        v=original[:,:,i].float();_,sd,ve,me=metrics(v)
        hp=v-blur(v);mp=blur(v)-blur(v,5)
        gain=(fine/ve-1).clamp(-.25,.25);mg=(mid/me-1).clamp(-.25,.25)
        delta=alpha*min(1.,(i-protect+1)/2)*(gain*hp+.35*mg*mp)
        delta=delta-delta.mean((-2,-1),keepdim=True)
        rms=delta.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-8)
        delta=delta*torch.minimum(torch.ones_like(rms),.02*sd/rms)
        updated=(v+delta).to(video.dtype)
        if not torch.isfinite(updated).all():raise ValueError('Nonfinite memory36 x0')
        video[:,:,i].copy_(updated)
        deltas.append((updated.float()-v).square().mean())
    return out,float(torch.stack(deltas).mean().sqrt()) if deltas else 0.
