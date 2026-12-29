"""Compact exact R60 direction construction; never form one whole latent per event.
Directions are actual sparse numeric support with 3 native-response columns.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from .geometry import temporal_modes

def rms(a):
    flat=np.asarray(a).ravel()
    if not flat.size:return 0.
    # float64 accumulation without a full float64 tensor copy
    acc=0.
    for i in range(0,flat.size,262144):
        z=flat[i:i+262144].astype('d',copy=False);acc+=float(np.sum(z*z,dtype='d'))
    return (acc/flat.size)**.5

def make(base,event):
    C,T,h,w=base.shape;H,W=event['H'],event['W']
    cy=event['y']*(h-1)/max(1,H-1);cx=event['x']*(w-1)/max(1,W-1)
    modes=temporal_modes(event['native_context'],T)
    # Ordinary 3 temporal modes only. R61's spatial gradient fallbacks
    # were unmeasured beyond its 3-first-column budget; no invented response.
    if len(modes)!=3:return None
    ys=np.flatnonzero(abs(np.arange(h)-cy)<=2.7);xs=np.flatnonzero(abs(np.arange(w)-cx)<=2.7)
    if not len(xs) or not len(ys):return None
    # Gaussian .8 uses radius round(4*.8)=3. Read exactly that halo; crop
    # interior after filtering with original nearest-boundary semantics.
    y0=max(0,int(ys[0])-3);y1=min(h,int(ys[-1])+4)
    x0=max(0,int(xs[0])-3);x1=min(w,int(xs[-1])+4)
    ts=np.flatnonzero(np.any(np.stack(modes)!=0,axis=0))
    if not len(ts) or ts.min()<3 or ts.max()>=T-2:return None
    block=base[:,ts,y0:y1,x0:x1]
    hf=block-gaussian_filter(block,(0,0,.8,.8),mode='nearest')
    hf=hf[:,:,ys-y0][:,:,:,xs-x0]
    spatial=np.exp(-.5*((ys[:,None]-cy)/1.2)**2-.5*((xs[None,:]-cx)/1.2)**2).astype('f')
    columns=[]
    for mode in modes:
        weights=mode[ts,None,None]*spatial[None]
        v=hf*weights[None];n=rms(v[:,weights!=0])
        if n<=1e-8:return None
        columns.append((v/n).astype('f').reshape(C,-1))
    # Flatten in canonical T,H,W order. Union includes all modes.
    idx=((ts[:,None,None]*h+ys[None,:,None])*w+xs[None,None,:]).ravel()
    D=np.stack(columns,axis=-1).reshape(C,len(idx),3)
    unit=rms(base.reshape(C,-1)[:,idx]);gram=D.reshape(-1,3).astype('d');gram=gram.T@gram/(C*len(idx))
    if unit<=1e-8 or not np.isfinite(D).all():return None
    return dict(idx=idx.astype('int64'),D=D,unit=unit,G=gram,tlo=int(ts[0]),thi=int(ts[-1])+1)
