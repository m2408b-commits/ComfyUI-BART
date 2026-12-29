"""Experimental causal clean-history reference. This only tests newly appearing
distortions when preceding predictions are trusted. Never treats prior raw
predictions as proven visually clean. No output latent replacement / blending."""
import numpy as np
from scipy.ndimage import uniform_filter,gaussian_filter
from scipy.optimize import least_squares
def rms(x):return float(np.sqrt(np.mean(np.square(x),dtype=np.float64)))
from .cross_reference import predict
def flow(ref,c,patch):
    C,T,H,W=c.shape
    # compare independent channel partitions; normalization per channel.
    p=(ref+c)*.5;r=c-ref;gx=np.gradient(p,axis=3);gy=np.gradient(p,axis=2)
    sc=np.maximum(np.sqrt(np.mean(r*r,axis=(1,2,3))),.02)[:,None,None,None]
    gx/=sc;gy/=sc;r/=sc
    def pool(x):return uniform_filter(x.mean(0),size=(1,patch,patch),mode='nearest')
    fields=[];fits=[]
    for j in (0,1):
        x=gx[j::2];y=gy[j::2];z=r[j::2]
        xx=pool(x*x);yy=pool(y*y);xy=pool(x*y);xz=pool(x*z);yz=pool(y*z);rr=pool(z*z)
        reg=.03*(xx+yy)+1e-6;det=(xx+reg)*(yy+reg)-xy*xy
        u=((yy+reg)*xz-xy*yz)/det;v=((xx+reg)*yz-xy*xz)/det
        fit=np.clip((2*(u*xz+v*yz)-(u*u*xx+2*u*v*xy+v*v*yy))/np.maximum(rr,1e-8),0.,1.)
        fields.append(np.stack([u,v],-1));fits.append(fit)
    return np.stack(fields),np.stack(fits)
def maps(history,c,priority,patch=3):
    r=predict(history,c,priority)
    if r is None:return None
    a,fit=flow(r,c,patch)
    # Analyze high-frequency field only, retaining no low-frequency intended motion.
    hi=a-gaussian_filter(a,(0,1.6,0,0,0),mode='nearest')
    avg=hi.mean(0)
    q=avg[4:-4];mag=np.sqrt(np.mean(np.sum(q*q,axis=-1),axis=0))
    def dot(v,w):return np.sum(v[4:-4]*w[4:-4],axis=(0,3))
    co=dot(hi[0],hi[1])/np.maximum(np.sqrt(dot(hi[0],hi[0])*dot(hi[1],hi[1])),1e-8)
    f=np.mean(fit,axis=(0,1))
    md=np.median(mag);mad=1.4826*np.median(np.abs(mag-md));z=(mag-md)/max(mad,1e-8)
    score=np.maximum(z,0)*np.maximum(co,0)*np.sqrt(f)
    return r,a,hi,dict(mag=mag,co=co,fit=f,z=z,score=score)
