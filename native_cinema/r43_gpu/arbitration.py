"""One-field arbitration by a common projected forward residual.
The comparison never uses the uncorrupted test target."""
import numpy as np
from ..r32_trial.cross_reference import predict
from .common import local_priority
from .projected_scan import projector,nuisance

def choose(history,c,old,new):
    T,H,W=c.shape[1:];p=local_priority((T,H,W),*old['peak'],8)
    for y,x in [new['peak']]:p=np.maximum(p,local_priority((T,H,W),y,x,8))
    r=predict(history,c,p)
    if r is None:return old,{'status':'NO_REF'}
    Y,X=np.mgrid[:H,:W];roi=((p==5).any(0))&(Y>0)&(Y<H-1)&(X>0)&(X<W-1)
    support=np.any(np.any(old['field']!=0,axis=-1),axis=0)|np.any(np.any(new['field']!=0,axis=-1),axis=0)
    y,x=np.nonzero(roi&support)
    if len(y)<8:return old,{'status':'SMALL'}
    sc=np.maximum(np.sqrt(np.mean((c-r)**2,axis=(1,2,3))),.02)[:,None,None]
    base=r[:,:,y,x];res=((c[:,:,y,x]-base)/sc).transpose(1,0,2)
    N=np.stack([(a[:,:,y,x]/sc).transpose(1,0,2) for a in nuisance(history,r)],-1)
    def forward(f):
        u=f[:,y,x,0];v=f[:,y,x,1];px=np.maximum(u,0);nx=np.maximum(-u,0);py=np.maximum(v,0);ny=np.maximum(-v,0)
        ax=(px*(r[:,:,y,x+1]-base)+nx*(r[:,:,y,x-1]-base)+py*(r[:,:,y+1,x]-base)+ny*(r[:,:,y-1,x]-base))
        for i,j,wx,wy in [(1,1,px,py),(-1,1,nx,py),(1,-1,px,ny),(-1,-1,nx,ny)]:
            ax+=wx*wy*(r[:,:,y+j,x+i]-r[:,:,y+j,x]-r[:,:,y,x+i]+base)
        return (ax/sc).transpose(1,0,2)
    a=res-forward(old['field']);b=res-forward(new['field'])
    ratios=[]
    for k in (0,1):
        cs=slice(k,None,2);P=projector(N[:,cs].reshape(T,-1,N.shape[-1]),.12)
        e=P(a[:,cs].reshape(T,-1));v=P(b[:,cs].reshape(T,-1))
        ratios.append(float(np.sum(v[3:-2]**2)/max(np.sum(e[3:-2]**2),1e-8)))
    # Stronger common objective in both independent channel sets, without
    # reducing the old periodic path by making its recurrence noisier.
    if max(ratios)<.98 and old['info'].get('period',0)==0:
        return new,{'status':'NEW','ratios':ratios}
    return old,{'status':'OLD','ratios':ratios}
