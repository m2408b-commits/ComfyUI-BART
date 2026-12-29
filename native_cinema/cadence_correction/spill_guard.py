"""Same 4-phase local spill metric as R62, avoid full double integral images."""
import numpy as np

def measure(diff,allowed,tile=32):
    d=np.asarray(diff,'f');allowed=np.asarray(allowed,bool)
    if d.ndim==2:d=d[...,None]
    H,W,C=d.shape
    if allowed.shape!=(H,W) or not np.isfinite(d).all():return None
    valid=~allowed;e=np.einsum('hwc,hwc->hw',d,d)*valid
    total_sq=float(e.sum(dtype='d'));n=int(valid.sum())*C
    peak=0.
    for oy,ox in ((0,0),(tile//2,0),(0,tile//2),(tile//2,tile//2)):
        ys=np.unique(np.maximum(np.arange(-oy,H,tile),0));xs=np.unique(np.maximum(np.arange(-ox,W,tile),0))
        def blocksum(a):return np.add.reduceat(np.add.reduceat(a,ys,axis=0,dtype='d'),xs,axis=1,dtype='d')
        cnt=blocksum(valid);sq=blocksum(e);good=cnt>=64
        if good.any():peak=max(peak,float(np.sqrt(np.max(np.maximum(sq[good],0)/(cnt[good]*C)))))
    return dict(total_sq=total_sq,count=n,frame_rms=(total_sq/max(n,1))**.5,local_peak=peak)

def allowed_for_frame(H,W,events,k):
    allowed=np.zeros((H,W),bool)
    for h in events:
        t=int(h['frame']);r=int(h['r']);x,y=h['coords'][3]
        if abs(k-t)>9:continue
        xa=max(0,int(np.ceil(x-2*r)));xb=min(W,int(np.floor(x+2*r))+1)
        ya=max(0,int(np.ceil(y-2*r)));yb=min(H,int(np.floor(y+2*r))+1)
        if xa<xb and ya<yb:allowed[ya:yb,xa:xb]=True
    return allowed
