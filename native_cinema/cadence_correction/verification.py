"""Only final full H3 native decode may pass. No pixel replacement."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .core import patch,hp,rms
from .cadence import feature_pair,aligned,energy_steps,bands
from .spill_guard import measure,allowed_for_frame

def feature(gray,event,offset=0):
    t=event['frame'];r=event['r'];c=event['coords'];tr=event['transforms'];norm=event['normalizers']
    return feature_pair(patch(gray(t-1-offset),*c[2],r),patch(gray(t-offset),*c[3],r),tr[2],norm)

def site_guard(gray,event):
    t=event['frame'];r=event['r'];c=event['coords'];tr=event['transforms'];norm=event['normalizers'];old=event['old'];a=event['baseline']
    new=[patch(gray(k),*xy,r) for k,xy in zip(range(t-3,t+3),c)]
    if not all(np.isfinite(v).all() for v in new):return dict(passed=False,reason='nonfinite_patch')
    d=[new[j]-old[j] for j in (2,3)];effect=max(rms(v) for v in d)
    if effect<1e-5:return dict(passed=False,reason='no_output_change',effect=effect)
    rg=np.s_[5:-5,5:-5];ratios=[rms(n[rg])/max(rms(b[rg]),1e-8) for j in (2,3) for n,b in zip(bands(new[j]),bands(old[j]))]
    low=max(rms(gaussian_filter(v,2.4)) for v in d);steps=energy_steps(aligned(new,tr),norm);orig=event['reference_steps'];other=[0,1,3,4]
    other_ok=bool(np.all(abs(steps[other]-orig[other])<=np.maximum(.015,.15*orig[other])))
    donor=[rms((hp(new[j])-hp(old[j]))[rg]) for j in (0,1,4,5)]
    lim=.25*min(rms(z-a) for z in event['targets'])*min(norm)
    gain=[1-rms(z-steps[2])/max(rms(z-a),1e-8) for z in event['targets']]
    ok=bool(min(gain)>=.45 and min(ratios)>=.90 and max(ratios)<=1.10 and low<=.012 and other_ok and max(donor)<=max(1e-5,lim))
    return dict(passed=ok,effect=effect,gain=gain,texture_ratios=ratios,low_structure=low,other_steps_preserved=other_ok,donor_change=donor,donor_limit=float(lim))

def final_guard(group,gray,base_rgb,out_rgb,N,H,W,check=lambda:None):
    sites=[site_guard(gray,e) for e in group]
    if not all(s['passed'] for s in sites):return dict(passed=False,reason='SITE_REJECT',sites=sites)
    # The weakest accepted local effect sets spill tolerance; a stronger
    # neighbouring correction cannot hide damage outside the selected union.
    effect=min(s['effect'] for s in sites);limit=max(.003,.22*effect)
    total=0.;num=0;worst=0.;peak=0.
    for k in range(N):
        check();b=np.asarray(base_rgb(k),'f');o=np.asarray(out_rgb(k),'f')
        if b.shape!=(H,W,3) or o.shape!=b.shape or not np.isfinite(b).all() or not np.isfinite(o).all():
            return dict(passed=False,reason='BAD_FRAME',sites=sites)
        d=o-b;m=measure(d,allowed_for_frame(H,W,group,k))
        if m is None:return dict(passed=False,reason='BAD_SPILL',sites=sites)
        total+=m['total_sq'];num+=m['count'];worst=max(worst,m['frame_rms']);peak=max(peak,m['local_peak'])
        if worst>limit or peak>limit:return dict(passed=False,reason='OUTSIDE_LOCAL_CHANGE',sites=sites,worst_outside=worst,peak_outside=peak,limit=limit)
    spill=(total/max(num,1))**.5/max(effect,1e-8)
    return dict(passed=bool(spill<=.10),reason='OK' if spill<=.10 else 'OUTSIDE_GLOBAL_CHANGE',sites=sites,spill_ratio=spill,worst_outside=worst,peak_outside=peak,limit=limit)
