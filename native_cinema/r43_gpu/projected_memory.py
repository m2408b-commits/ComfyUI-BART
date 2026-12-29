"""Experimental memory for defects first apparent in the last raw prediction.
Use two independently confirmed observations before transferring a field.
Not a solution for early persistent corruption."""
import numpy as np
from .multi_final_wide import compose,scan as oldscan
from .projected_scan import scan as newscan
from .innovation_projection import refine_candidate
from .hybrid_v2 import correct

def get_fields(h,c):
    old,_=oldscan(h,c)
    cand=[]
    for a in old:
        b,d=refine_candidate(h,c,a)
        if d['status'] in ['PROJECTED','PERIODIC_UNCHANGED']:cand.append(b)
        else:cand.append(a)
    new,_=newscan(h,c)
    for a in new:
        if not any(np.sum((np.array(a['peak'])-np.array(b['peak']))**2)<25 for b in cand):cand.append(a)
    return cand

def correct_memory(history,c,enabled=True):
    o,info=correct(history,c,enabled)
    if not enabled or len(history)<5 or info['chosen']:
        return o,{'status':'DIRECT',**info}
    pre=history[:-1]
    obs=get_fields(pre,history[-1]);fin=get_fields(pre,c)
    accepted=[];logs=[]
    for a in fin:
        near=[b for b in obs if np.sum((np.array(a['peak'])-np.array(b['peak']))**2)<16]
        if not near:continue
        b=max(near,key=lambda z:z['strength']);f,g=a['field'],b['field'];mask=np.any(f!=0,axis=-1)&np.any(g!=0,axis=-1)
        if mask.sum()<30:continue
        co=float(np.sum(f[mask]*g[mask])/max(np.linalg.norm(f[mask])*np.linalg.norm(g[mask]),1e-8))
        rho=float(np.linalg.norm(f)/max(np.linalg.norm(g),1e-8))
        logs.append({'peak':a['peak'],'agreement':co,'ratio':rho})
        if co>=.90 and .60<rho<1.6:
            accepted.append({**a,'source':'R41_LATE_MEMORY'})
    v,i=compose(c,accepted);return v,{'status':'MEMORY','checks':logs,'chosen':[{'source':a['source'],'peak':a['peak']} for a in accepted],**i}
