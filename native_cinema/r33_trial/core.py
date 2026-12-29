"""R33 final-latent bridge. R32 inverse is preserved; intervention is moved to
actual decoder input. Controlled onset tests are NOT natural repair proof."""
import numpy as np
from ..r32_trial.protocol import make_priority,inject,score,digest,rms
from .anchor_final import correct
from ..r32_trial.cross_estimator import maps

REGIONS={'eye_left':(25/60,15/36),'eye_center':(29/60,14/36),'eye_right':(33/60,15/36)}

def affine_bridge(internal,public):
    """Verify same CTHW latent, allowing only channelwise affine VAE format.
    Train on a subset; validate entire latent. Reject unknown layout/format."""
    if internal.shape!=public.shape or internal.ndim!=4 or not np.isfinite(internal).all() or not np.isfinite(public).all():raise ValueError('incompatible final/internal latent')
    c=internal.shape[0];x=internal.reshape(c,-1);y=public.reshape(c,-1)
    if np.array_equal(x,y):return np.ones((c,1,1,1),'f'),np.zeros((c,1,1,1),'f'),{'relative_rms':0.,'max_channel_relative_rms':0.,'kind':'identity'}
    ids=np.arange(0,x.shape[1],max(1,x.shape[1]//16000));a=x[:,ids].astype('d');b=y[:,ids].astype('d')
    am=a.mean(1);bm=b.mean(1);var=np.mean((a-am[:,None])**2,axis=1)
    if np.any(var<1e-8):raise ValueError('flat channel in format bridge')
    gain=np.mean((a-am[:,None])*(b-bm[:,None]),axis=1)/var;offset=bm-gain*am
    if np.any(abs(gain)<.0001) or np.any(abs(gain)>1000):raise ValueError('unsafe affine bridge gain')
    pred=(x*gain[:,None]+offset[:,None]);err=np.sqrt(np.mean((pred-y)**2,axis=1));ref=np.maximum(np.std(y,axis=1),1e-8);rel=err/ref
    if max(rel)>.002:raise ValueError(f'final latent format not verified: relative channel RMSE {max(rel):.6g}')
    return gain.astype('f').reshape(c,1,1,1),offset.astype('f').reshape(c,1,1,1),{'relative_rms':float(np.linalg.norm(pred-y)/max(np.linalg.norm(y),1e-8)),'max_channel_relative_rms':float(max(rel)),'kind':'verified_channel_affine'}

def correct_final(history,damaged,priority):
    # Use k5-7; locked after development on external captured H3 trajectory.
    out,mask,info=correct(history,damaged,priority,enabled=True)
    if not np.isfinite(out).all() or not np.array_equal(out[:,~mask],damaged[:,~mask]) or np.any(mask&(priority<5)):
        raise ValueError('unsafe R33 correction')
    return out,mask,info

def diagnostic(history,current,region):
    cx,cy=REGIONS[region];p,center=make_priority(current.shape,dict(center_x=cx,center_y=cy))
    ret=maps(history,current,p,patch=3)
    if ret is None:return {'status':'NO_REFERENCE','region':region}
    ref,fields,hi,d=ret;eligible=(p==5).any(0);z=d['z'][eligible];co=d['co'][eligible];fit=d['fit'][eligible]
    joint=(z>5)&(co>.85)&(fit>.12)
    return dict(region=region,center=list(center),reference_error=rms((ref-current)[:,p<3])/max(rms(current[:,p<3]),1e-8),max_z=float(z.max()),max_coherence=float(co.max()),max_fit=float(fit.max()),eligible=int(len(z)),z_gate=int((z>5).sum()),coherence_gate=int((co>.85).sum()),fit_gate=int((fit>.12).sum()),all_gates=int(joint.sum()),score=float(np.max(d['score'][eligible]*joint)))

def probe(history,current):
    """Unforced evidence across actual denoising stages; no truth assumed."""
    rows=[]
    for k in (3,5,7):
        for region in REGIONS:
            rows.append({'stage':k+1,**diagnostic(history[k-3:k],history[k],region)})
    for region in REGIONS:rows.append({'stage':'final',**diagnostic(history[4:7],current,region)})
    return rows

def prepare(history,internal,public,wave='aperiodic',region='eye_center'):
    if len(history)!=8 or any(h.shape!=internal.shape for h in history):raise ValueError('eight compatible raw predictions required')
    gain,offset,bridge=affine_bridge(internal,public);h=[np.ascontiguousarray(x*gain+offset,dtype='f') for x in history]
    p,center=make_priority(public.shape,dict(center_x=REGIONS[region][0],center_y=REGIONS[region][1]))
    b=inject(public,p,center,wave)
    c,mask,info=correct_final(h[4:7],b,p)
    # Natural path is diagnostic, not approved for production. Evaluate same
    # unmodified final tensor once, no stacking of overlapping repairs.
    natural=[]
    for name,(cx,cy) in REGIONS.items():
        q,_=make_priority(public.shape,dict(center_x=cx,center_y=cy))
        o,m,details=correct_final(h[4:7],public,q);natural.append((name,o,m,details))
    # Do NOT choose by natural visual error (no ground truth). Only report
    # individual evidence; if any candidates, decode strongest score once.
    chosen=max(natural,key=lambda x:float(x[3].get('score',0)) if x[2].any() else -1.)
    d=chosen[1] if chosen[2].any() else public
    return {'A':public,'B':b,'C':c,'D':d},dict(bridge=bridge,region=region,center=list(center),wave=wave,controlled=score(public,b,c,center),controlled_status=info,controlled_tokens=int(mask.sum()),natural_candidates=[dict(region=n,status=i['status'],tokens=int(m.sum()),details=i) for n,o,m,i in natural],natural_selected=chosen[0] if chosen[2].any() else None,diagnostics=probe(h,public))
