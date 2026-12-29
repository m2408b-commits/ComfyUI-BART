"""Bounded real-valued video grading; no spatial filtering of output pixels."""
import torch

MODES = ('Adaptive Cinema', 'Reference Lock', 'Natural', 'Temporal Only')

def stats(images):
    # Compact spatial sample, retained only as statistics. RGB assumed [0,1].
    h,w=images.shape[1:3]
    x=images[:,::max(1,h//48),::max(1,w//48),:3].float()
    if not torch.isfinite(x).all():
        raise ValueError('Non-finite sampled pixels')
    weights=x.new_tensor([.2126,.7152,.0722])
    y=(x*weights).sum(-1,keepdim=True)
    c=x-y
    mean=c.mean((1,2)); lum=y.mean((1,2))
    # Compact coarse spatial signature to identify abrupt cuts.
    sig=torch.nn.functional.adaptive_avg_pool2d(x.permute(0,3,1,2),(4,4)).flatten(1)
    return torch.cat([mean,lum,sig],dim=1).cpu()

def plan(s, ref, mode, strength, temporal, sensitivity, preserve_lighting, anti_flicker, scene_guard):
    n=len(s); c=s[:,:3]; y=s[:,3:4]; r=ref[:3]; ry=ref[3:4]
    # Larger sensitivity = more conservative. Distances are RGB/chroma units, not semantic labels.
    limit=.20-.14*sensitivity
    dist=(c-r).abs().amax(1); light=(y-ry).abs().flatten()
    gate=(1-dist/limit).clamp(0,1).square() if scene_guard else torch.ones_like(dist)
    if preserve_lighting and scene_guard:
        gate=gate*(1-light/.35).clamp(0,1)
    # Whole-scene protection on sustained divergence; no forcing different environments.
    cuts=torch.zeros(n,dtype=torch.bool); cuts[0]=True
    if n>1 and scene_guard:
        cuts[1:]=(s[1:,4:]-s[:-1,4:]).abs().mean(1) > (.20-.12*sensitivity)
    starts=cuts.nonzero().flatten().tolist()+[n]
    delta=torch.zeros((n,3)); ldelta=torch.zeros((n,1)); used=gate.clone()
    for a,b in zip(starts[:-1],starts[1:]):
        # Smooth correction parameters only; no cross-cut state and no frame blending.
        seg=c[a:b]; g=gate[a:b]; yy=y[a:b]
        if scene_guard:
            g=torch.minimum(g,torch.full_like(g,float(g.median())))
        used[a:b]=g
        factor={'Adaptive Cinema':.80,'Reference Lock':1.,'Natural':.40,'Temporal Only':0.}[mode]
        d=(r-seg)*g[:,None]*strength*factor
        if not preserve_lighting:
            ldelta[a:b]=(ry-yy)*g[:,None]*strength*factor*.35
        if anti_flicker and b-a>=3:
            # Only brief chroma spikes; sustained shifts are not corrected by this term.
            prev=seg[:-2]; cur=seg[1:-1]; nxt=seg[2:]
            agree=(prev-nxt).abs().amax(1)<.025
            err=((prev+nxt)*.5-cur)
            small=err.abs().amax(1)<.07
            d[1:-1]+=err*(agree&small)[:,None]*strength*temporal*.65
        # Low-pass the reference correction, not the transient anti-flicker term.
        if temporal>0 and b-a>1 and factor>0:
            base=(r-seg)*g[:,None]*strength*factor
            sm=base.clone(); alpha=temporal*.85
            for i in range(1,len(sm)):
                sm[i]=alpha*sm[i-1]+(1-alpha)*base[i]
            for i in range(len(sm)-2,-1,-1):
                sm[i]=alpha*sm[i+1]+(1-alpha)*sm[i]
            # Never smear a large reference correction into a protected frame.
            sm=sm*g[:,None]
            d=d-base+sm
        delta[a:b]=d.clamp(-.08,.08)
    # Enforce zero-luma chroma shift after channel clipping.
    weights=delta.new_tensor([.2126,.7152,.0722]); delta-= (delta*weights).sum(1,keepdim=True)
    return delta,ldelta.clamp(-.04,.04),used,cuts

def grade(reference, video, *, mode='Adaptive Cinema', strength=.35, temporal=.85, sensitivity=.75,
          preserve_lighting=True, anti_flicker=True, scene_guard=True, optimize_memory=False, chunk_size=4,
          progress=lambda *args:None, cancel=lambda:None):
    if video.ndim!=4 or video.shape[-1]!=3 or not len(video): raise ValueError('Expected non-empty BHWC RGB video')
    if reference.ndim!=4 or reference.shape[-1]!=3 or not len(reference): raise ValueError('Expected BHWC RGB reference')
    if not video.is_floating_point(): raise ValueError('Expected floating point IMAGE')
    n=len(video); step=1 if optimize_memory else max(1,int(chunk_size))
    device=torch.device('cpu') if optimize_memory else video.device
    with torch.no_grad():
        if strength==0:
            progress('done',n,n,0.,0,'Strength 0 – original'); return video
        rs=stats(reference[:1].to(device))[0]
        parts=[]
        for a in range(0,n,step):
            cancel(); b=min(n,a+step); parts.append(stats(video[a:b].to(device)))
            progress('analysis',b,n,0.,0,'Analýza barev')
        d,l,g,cuts=plan(torch.cat(parts),rs,mode,strength,temporal,sensitivity,preserve_lighting,anti_flicker,scene_guard)
        out=torch.empty_like(video); protected=float((g<.1).float().mean()); nc=int(cuts.sum())-1
        for a in range(0,n,step):
            cancel(); b=min(n,a+step); x=video[a:b].to(device=device,dtype=torch.float32)
            if not torch.isfinite(x).all(): raise ValueError('Non-finite video pixels')
            shift=(d[a:b]+l[a:b]).to(device)[:,None,None,:]
            # Reduce shift uniformly per pixel to preserve luma and avoid clipping hue channels.
            bound=torch.where(shift>0,(1-x)/shift.clamp_min(1e-8),torch.where(shift<0,x/(-shift).clamp_min(1e-8),torch.ones_like(x)))
            scale=bound.amin(-1,keepdim=True).clamp(0,1)
            result=x+shift*scale
            if not torch.isfinite(result).all(): raise ValueError('Non-finite graded pixels')
            out[a:b].copy_(result.to(dtype=video.dtype))
            progress('grade',b,n,protected,nc,'Korekce snímků')
        progress('done',n,n,protected,nc,'Hotovo'); return out
