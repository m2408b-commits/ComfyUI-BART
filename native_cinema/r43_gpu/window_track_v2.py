"""Moving ROI fallback when global stationary detector has no region.
Requires mutually consistent overlapping window measurements before a
global independently validated trajectory. No local crop output is used."""
import numpy as np
from .projected_scan import scan
from .moving_projected_v4 import refine
from .multi_final_wide import compose

def fallback(history,c):
    T,H,W=c.shape[1:]
    if T<32:return c,{'status':'SHORT','tracks':[]}
    w=min(T,28);starts=list(range(0,T-w+1,12))
    if starts[-1]!=T-w:starts.append(T-w)
    observations=[]
    for lo in starts:
        hi=lo+w
        cs,_=scan([a[:,lo:hi] for a in history],c[:,lo:hi])
        for a in cs:
            f=np.zeros((T,H,W,2),'f');f[lo:hi]=a['field']
            observations.append({**a,'field':f,'window':[lo,hi]})
    groups=[]
    for a in observations:
        near=[g for g in groups if any(np.sum((np.array(a['peak'])-np.array(b['peak']))**2)<49 for b in g)]
        if near:near[0].append(a)
        else:groups.append([a])
    out=[];logs=[]
    for g in groups:
        if len(set(tuple(a['window']) for a in g))<2:continue
        matches=0
        for i,a in enumerate(g):
            for b in g[i+1:]:
                if a['window']==b['window']:continue
                f1,f2=a['field'],b['field'];mask=np.any(f1!=0,axis=-1)&np.any(f2!=0,axis=-1)
                if mask.sum()<30:continue
                co=np.sum(f1[mask]*f2[mask])/max(np.linalg.norm(f1[mask])*np.linalg.norm(f2[mask]),1e-8)
                if co>.75:matches+=1
        if not matches:continue
        # Construct only a tracker initialization from overlapping windows.
        f=np.zeros_like(g[0]['field']);den=np.zeros((T,H,W),'f')
        for a in g:
            m=np.any(a['field']!=0,axis=-1);f[m]+=a['field'][m];den[m]+=1.
        f/=np.maximum(den[...,None],1.)
        s=max(g,key=lambda a:a['strength']);center=np.mean([a['peak'] for a in g],axis=0).round().astype(int).tolist()
        proposal={**s,'field':f,'peak':center}
        b,d=refine(history,c,proposal,window_seed=True);logs.append({'windows':len(g),'matches':matches,**d})
        if d['status']=='TRACK':out.append(b)
    v,info=compose(c,out)
    return v,{'status':'WINDOW_TRACK','chosen':[{'source':a['source'],'peak':a['peak']} for a in out],'tracks':logs,**info}
