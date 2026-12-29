"""Exact isolated R31 spatial inverse (no change to mathematics)."""
import numpy as np

def rms(x):return float(np.sqrt(np.mean(np.square(x),dtype=np.float64)))

def inverse(c,u,v,m,cap=.035,iterations=12):
    """Solve forward bilinear mixing for one estimated spatial field.
    No temporal token averaging. Bound displacement, dose and finite values."""
    t,y,x=np.nonzero(m)
    if not len(t):return c
    lim=np.minimum(1,.48/np.maximum(np.hypot(u[t,y,x],v[t,y,x]),1e-8))
    ux=u[t,y,x]*lim;vy=v[t,y,x]*lim
    dx=np.where(ux>=0,1,-1);dy=np.where(vy>=0,1,-1)
    wx=np.abs(ux)[None];wy=np.abs(vy)[None]
    center=1-wx-wy+wx*wy
    o=c.copy()
    # Relaxed Jacobi inversion, hard bounded per coefficient.
    original=c[:,t,y,x]
    bound=3*np.maximum(np.abs(original),np.std(c,axis=(1,2,3))[:,None])+.001
    for _ in range(iterations):
        val=(original-wx*(1-wy)*o[:,t,y,x+dx]-wy*(1-wx)*o[:,t,y+dy,x]-wx*wy*o[:,t,y+dy,x+dx])/np.maximum(center,.25)
        o[:,t,y,x]=np.clip(.65*val+.35*o[:,t,y,x],original-bound,original+bound)
    delta=o-c
    scale=min(1.,cap*rms(c)/max(rms(delta),1e-10))
    return c+delta*scale

