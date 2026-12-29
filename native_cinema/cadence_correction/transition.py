"""Phase-specific transition hypothesis, no pixel replacement.
Six distinct frames: left reference step, transition to repair, right
reference step. Fit low-frequency registration only on original frames;
freeze it so a decoder probe can't hide a changed geometry by re-registering.
The targets express smooth evolution, not ground-truth art restoration.
"""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from .core import hp,rms,cos

def transform(a,b):
    A=gaussian_filter(a,2.0);B=gaussian_filter(b,2.0);Y,X=np.mgrid[:a.shape[0],:a.shape[1]];reg=np.s_[5:-5,5:-5];Ag=A[reg];Ag=(Ag-Ag.mean())/max(Ag.std(),.01);gy,gx=np.gradient(B);sy=sx=0.
    for _ in range(4):
        grid=[Y+sy,X+sx];u=map_coordinates(B,grid,order=1,mode='nearest')[reg];std=max(u.std(),.01);res=(Ag-(u-u.mean())/std).ravel();x=map_coordinates(gx,grid,order=1,mode='nearest')[reg].ravel()/std;y=map_coordinates(gy,grid,order=1,mode='nearest')[reg].ravel()/std
        G=np.stack([x,y],axis=1).astype('d');w=1/np.maximum(1,abs(res)/.5);co=np.linalg.solve((G.T*w)@G+.03*np.eye(2),(G.T*w)@res);sx=float(np.clip(sx+np.clip(co[0],-.6,.6),-1.6,1.6));sy=float(np.clip(sy+np.clip(co[1],-.6,.6),-1.6,1.6))
        if np.linalg.norm(co)<.025:break
    z=map_coordinates(b,[Y+sy,X+sx],order=3,mode='nearest').astype('f');al=gaussian_filter(a,2.4);bl=gaussian_filter(z,2.4);ac=al-al.mean();bc=bl-bl.mean();gain=float(np.clip(np.sum(ac*bc)/max(np.sum(bc*bc),1e-8),.8,1.2));off=float(al.mean()-gain*bl.mean());return (sy,sx,gain,off)

def warp(b,tr):
    sy,sx,gain,off=tr;Y,X=np.mgrid[:b.shape[0],:b.shape[1]]
    return map_coordinates(b,[Y+sy,X+sx],order=3,mode='nearest').astype('f')*gain+off


def feature(patches,transforms):
    # Central transition t-1 -> t. Registration is precomputed on baseline.
    return hp(patches[3])-hp(warp(patches[2],transforms[2]))


def transition_event(patches,*,min_gain=.8):
    a=patches[3];m=np.zeros(a.shape,bool);m[5:-5,5:-5]=True
    if len(patches)!=6 or any(p.shape!=a.shape or not np.isfinite(p).all() for p in patches):return None,{'status':'BAD_INPUT'}
    tr=[transform(a,b) if j!=3 else (0.,0.,1.,0.) for j,b in enumerate(patches)]
    w=[warp(b,q) if j!=3 else a for j,(b,q) in enumerate(zip(patches,tr))];h=[hp(b) for b in w];lo=[gaussian_filter(b,2.4) for b in w];A=h[3]-h[2];left=h[1]-h[0];right=h[5]-h[4];n0=rms(A[m]);n1=rms((A-left)[m]);n2=rms((A-right)[m]);dist=rms((left-right)[m]);upper=1-dist/max(n1+n2,1e-9)
    ratio=n0/max(rms(left[m]),rms(right[m]),1e-8);low=max(rms((lo[3]-b)[m]) for b in lo);agreement=min(cos(h[3][m],b[m]) for b in h);move=max(np.hypot(*q[:2]) for q in tr);texture=min(rms(b[m]) for b in h)
    r=dict(status='REJECT',upper=upper,ratio=ratio,low=low,agreement=agreement,move=move,texture=texture,transition_rms=n0,near_rms=n1,far_rms=n2)
    # Gates frozen before actual holdout evaluation. Protect ordinary scene
    # changes, under-supported texture, saturated registration and donor conflict.
    if n0<.003 or min(n1,n2)<.002 or ratio<1.6 or low>.025 or agreement<.88 or move>1.5 or texture<.004 or upper<min_gain:return None,r
    r['status']='TRANSITION_HYPOTHESIS'
    return dict(baseline=A,targets=(left,right),region=m,score=min(n1,n2)*upper,upper=upper,transforms=tr,kind='transition'),r
