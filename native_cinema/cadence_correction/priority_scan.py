"""Research-only R62: same cadence gates, optional tracked priority locations.
No anatomical/identity inference in this module. Inputs are supplied by a
detector/tracker, and may be absent. Priority does not relax acceptance.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from .core import patch
from .cadence import event_from_six
from .geometry import pair_context

def scan_priority(gray,N,H,W,tracks,*,pulse=(0,4,8),budget=96,max_hypotheses=16):
    n=(N-5)//17;r=23
    if N!=17*n+5 or n<3 or len(tracks)>24:return [],dict(status='UNSUPPORTED')
    names=[];coords=[]
    for name,p in tracks.items():
        p=np.asarray(p,'f')
        if p.shape!=(N,2) or not np.isfinite(p).all():continue
        if not ((p[:,0]>=r+5)&(p[:,0]<W-r-5)&(p[:,1]>=r+5)&(p[:,1]<H-r-5)).all():continue
        names.append(name);coords.append(p)
    if not names:return [],dict(status='NO_TRACKS',hypotheses=0)
    coords=np.stack(coords,axis=1);K=len(names)
    E=np.empty((n,12,K),'f');low=np.empty_like(E);signal=np.empty_like(E)
    rr=np.s_[:,5:-5,5:-5]
    def patches(t):
        a=np.asarray(gray(t),'f');return np.stack([patch(a,*xy,r) for xy in coords[t]])
    def f(t):
        a=patches(t);l=gaussian_filter(a,(0,2.4,2.4),mode='nearest');h=a-gaussian_filter(a,(0,1.25,1.25),mode='nearest');return l,h,np.sqrt(np.mean(h[rr]**2,axis=(1,2)))
    for g in range(n):
        pl,ph,pr=f(g*17+4)
        for j in range(12):
            vl,vh,vr=f(g*17+5+j);s=(vr+pr)*.5
            E[g,j]=np.sqrt(np.mean((vh[rr]-ph[rr])**2,axis=(1,2)))/np.maximum(s,.001)
            low[g,j]=np.sqrt(np.mean((vl[rr]-pl[rr])**2,axis=(1,2)));signal[g,j]=s
            pl,ph,pr=vl,vh,vr
    control=[i for i in range(12) if i not in pulse]
    ratio=np.median(E[:,pulse,:],axis=1)/np.maximum(np.median(E[:,control,:],axis=1),1e-5)
    cand=[[] for _ in names]
    for g in range(n):
        others=np.delete(ratio,g,axis=0);ad=(np.median(others,axis=0)>=1.4)&(np.mean(others>1,axis=0)>=.75)
        for j in pulse:
            t=g*17+5+j
            if pair_context(t,N,5*n+2) is None:continue
            q=E[g,j]/np.maximum(np.median(E[g,control],axis=0),1e-5)
            for k in np.flatnonzero(ad&(q>=1.6)&(signal[g,j]>=.004)&(low[g,j]<=.035)):
                cand[k].append((float(q[k]*signal[g,j,k]),t))
    for c in cand:c.sort(reverse=True)
    tested=0;selected=[[] for _ in names];prefilter=sum(map(len,cand))
    # Round-robin across supplied priority regions. Every candidate must
    # pass the unchanged 80% target feasibility and all exact gates.
    while tested<budget and any(cand):
        for k,c in enumerate(cand):
            if not c or tested>=budget:continue
            prefilter_score,t=c.pop(0);tested+=1
            q=coords[t-3:t+3,k];ps=[patch(np.asarray(gray(j),'f'),*xy,r) for j,xy in zip(range(t-3,t+3),q)];e,m=event_from_six(ps)
            if e is not None:selected[k].append(dict(frame=t,r=r,coords=q.tolist(),score=float(e['score']),upper=float(e['upper']),kind='cadence',priority=names[k],prefilter=prefilter_score))
    for c in selected:c.sort(key=lambda h:h['score'],reverse=True)
    admitted=sum(map(len,selected));out=[]
    while len(out)<max_hypotheses and any(selected):
        for k in sorted(range(K),key=lambda k:selected[k][0]['score'] if selected[k] else -1,reverse=True):
            if selected[k] and len(out)<max_hypotheses:out.append(selected[k].pop(0))
    return out,dict(status='SCANNED',tracks=K,prefilter=prefilter,verified=tested,admitted=admitted,hypotheses=len(out),regions=len({h['priority'] for h in out}))
