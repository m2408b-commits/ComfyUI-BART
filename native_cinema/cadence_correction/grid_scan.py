"""Bounded generic native-frame scanner; no detector or anatomy labels.
Stock chunk phase is a precondition, not proof of artifact. Local evidence
must hold in other complete chunks, then six actual frames verify the target.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from .core import patch
from .cadence import event_from_six
from .geometry import pair_context

def scan(gray,N,H,W,*,budget=96,max_hypotheses=16):
    n=(N-5)//17
    if N!=17*n+5 or n<3 or not 1<=budget<=192:return [],{'status':'UNSUPPORTED_GEOMETRY'}
    r=23;scale=max(1.,min(H/576,W/960));stride=max(48,int(round(72*scale)))
    # fixed interior grid, evenly spaced to cover the canvas (not faces).
    xs=np.arange(r+8,W-r-8,stride);ys=np.arange(r+8,H-r-8,stride);centers=[(int(x),int(y)) for y in ys for x in xs]
    if len(centers)>192:return [],{'status':'GRID_BUDGET'}
    if not centers:return [],{'status':'EMPTY_GRID'}
    # Only small tile tensors cached. Crop original frames, no downscaled
    # texture or frame-to-frame resampling in prefilter.
    e=np.full((n,12,len(centers)),np.nan,'f');signal=np.zeros_like(e);low=np.zeros_like(e)
    def tiles(t):
        a=np.asarray(gray(t),'f');return np.stack([a[y-r:y+r+1,x-r:x+r+1] for x,y in centers])
    rr=(slice(None),slice(5,-5),slice(5,-5));axis=(1,2)
    for g in range(n):
        p=tiles(g*17+4);pl=gaussian_filter(p,(0,2.4,2.4));ph=p-gaussian_filter(p,(0,1.25,1.25));pr=np.sqrt(np.mean(ph[rr]**2,axis=axis))
        for j in range(12):
            v=tiles(g*17+5+j);vl=gaussian_filter(v,(0,2.4,2.4));vh=v-gaussian_filter(v,(0,1.25,1.25));vr=np.sqrt(np.mean(vh[rr]**2,axis=axis));d=np.sqrt(np.mean((vh[rr]-ph[rr])**2,axis=axis));l=np.sqrt(np.mean((vl[rr]-pl[rr])**2,axis=axis));s=.5*(vr+pr)
            e[g,j]=d/np.maximum(s,.001);signal[g,j]=s;low[g,j]=l;p=v;ph=vh;pl=vl;pr=vr
    pulse=(0,4,8);control=[i for i in range(12) if i not in pulse];ratio=np.median(e[:,pulse,:],axis=1)/np.maximum(np.median(e[:,control,:],axis=1),1e-5)
    candidates=[]
    for g in range(n):
        other=np.delete(ratio,g,axis=0);admitted=(np.median(other,axis=0)>=1.4)&(np.mean(other>1,axis=0)>=.75)
        for j in pulse:
            if pair_context(g*17+5+j,N,5*n+2) is None:continue
            q=e[g,j]/np.maximum(np.median(e[g,control],axis=0),1e-5)
            for k in np.flatnonzero(admitted & (q>=1.6) & (signal[g,j]>=.004) & (low[g,j]<=.035)):
                candidates.append((float(q[k]*signal[g,j,k]),g*17+5+j,int(k)))
    candidates.sort(reverse=True);selected=[];counts={};seen=set();tested=0
    # Deterministic bounded diversity avoids spending all native probes on
    # one tiny patch or one time step. Exact verification remains mandatory.
    for score,t,k in candidates:
        if tested>=budget or len(selected)>=max_hypotheses:break
        if counts.get(t,0)>=8:continue
        x,y=centers[k];key=(t,k)
        if key in seen:continue
        seen.add(key);counts[t]=counts.get(t,0)+1;tested+=1
        coords=np.array([[x,y]]*6,'f');indices=list(range(t-3,t+3));ps=[patch(np.asarray(gray(j),'f'),x,y,r) for j in indices];event,meas=event_from_six(ps)
        if event is None:continue
        selected.append({'frame':int(t),'r':r,'coords':coords.tolist(),'score':float(event['score']),'upper':float(event['upper']),'kind':'cadence','prefilter':score})
    selected.sort(key=lambda x:x['score'],reverse=True)
    return selected,{'status':'SCANNED','groups':n,'tiles':len(centers),'prefilter_candidates':len(candidates),'verified':tested,'hypotheses':len(selected)}
