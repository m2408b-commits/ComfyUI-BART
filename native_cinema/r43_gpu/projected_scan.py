"""Experimental R41. A denoising-increment nuisance projector in the motion
measurement itself. Independent channels, robust localization, whole-frame
search, stationary compact geometry. No changes to input latent/reference."""
import numpy as np
from scipy.ndimage import uniform_filter,gaussian_filter,maximum_filter
from scipy.optimize import least_squares
from ..r32_trial.cross_reference import predict
from ..r32_trial.cross_estimator import rms
from .common import local_priority
from .multi_final_wide import compose

def nuisance(history,r):
    return [r-history[-1],history[-1]-history[-2],history[-2]-history[-3],history[-3]-history[-4]]
def projector(N,ridge=.18):
    N=N.astype('f')
    N=N/np.maximum(np.linalg.norm(N,axis=-2,keepdims=True),1e-8)
    M=np.linalg.inv(np.swapaxes(N,-1,-2)@N+np.eye(N.shape[-1],dtype='f')*ridge)
    def apply(x):
        return x-(N@(M@(np.swapaxes(N,-1,-2)@x[...,None])))[...,0]
    return apply

def projected_flow(history,r,c,patch=3):
    sc=np.maximum(np.sqrt(np.mean((c-r)**2,axis=(1,2,3))),.02)[:,None,None,None]
    d=(c-r)/sc
    # True gradient of candidate reference (central linearization only for scan).
    gx=np.gradient(r,axis=3)/sc;gy=np.gradient(r,axis=2)/sc
    N=np.stack([a/sc for a in nuisance(history,r)],-1)
    fields=[];fits=[]
    for group in (0,1):
        ss=slice(group,None,2);P=projector(N[ss].transpose(1,2,3,0,4))
        x,y,z=[P(a[ss].transpose(1,2,3,0)).transpose(3,0,1,2) for a in (gx,gy,d)]
        def pool(a):return uniform_filter(a.mean(0),size=(1,patch,patch),mode='nearest')
        xx,yy,xy,xz,yz,zz=[pool(a) for a in (x*x,y*y,x*y,x*z,y*z,z*z)]
        reg=.025*(xx+yy)+1e-6;det=(xx+reg)*(yy+reg)-xy*xy
        u=((yy+reg)*xz-xy*yz)/det;v=((xx+reg)*yz-xy*xz)/det
        fit=np.clip((2*(u*xz+v*yz)-(u*u*xx+2*u*v*xy+v*v*yy))/np.maximum(zz,1e-8),0.,1.)
        fields.append(np.stack([u,v],-1));fits.append(fit)
    return np.stack(fields),np.stack(fits)

def candidates(history,c,limit=12):
    T,H,W=c.shape[1:];p=np.ones((T,H,W),np.uint8)
    r=predict(history,c,p)
    if r is None or rms(r-c)/max(rms(c),1e-8)>.095:return []
    a,fit=projected_flow(history,r,c,3)
    hp=a-gaussian_filter(a,(0,1.6,0,0,0),mode='nearest');q=hp[:,:, :, :, :][:,4:-4]
    m=q.mean(0);mag=np.sqrt(np.mean(np.sum(m*m,axis=-1),axis=0))
    co=np.sum(q[0]*q[1],axis=(0,3))/np.maximum(np.sqrt(np.sum(q[0]**2,axis=(0,3))*np.sum(q[1]**2,axis=(0,3))),1e-8)
    med=np.median(mag);z=(mag-med)/max(1.4826*np.median(np.abs(mag-med)),1e-8)
    f=np.mean(fit,axis=(0,1));score=z*np.maximum(co,0)*np.sqrt(f)
    score=np.where((z>5)&(co>.85)&(f>.12)&(mag>.028),score,0)
    score[:5]=score[-5:]=0;score[:,:5]=score[:,-5:]=0
    coords=np.argwhere((score==maximum_filter(score,size=5))&(score>=2.0))
    return [(int(y),int(x),float(score[y,x]),float(mag[y,x]),float(co[y,x])) for y,x in sorted(coords,key=lambda xy:score[tuple(xy)],reverse=True)[:limit]]

def fit_candidate(history,c,cy,cx,s0):
    T,H,W=c.shape[1:];Y,X=np.mgrid[:H,:W];p=local_priority((T,H,W),cy,cx,8)
    r=predict(history,c,p)
    if r is None or rms((c-r)[:,p<3])/max(rms(c[:,p<3]),1e-8)>.095:return None,{'status':'BAD_REF'}
    a,fit=projected_flow(history,r,c,1)
    hp=a-gaussian_filter(a,(0,1.6,0,0,0),mode='nearest')
    q=hp.mean(0)[:,cy,cx];norm=np.sqrt(np.mean(np.sum(q[4:-4]**2,axis=-1)))
    if norm<.028:return None,{'status':'WEAK'}
    near=(Y-cy)**2+(X-cx)**2<=64
    yy,xx=np.nonzero(near&(Y>0)&(Y<H-1)&(X>0)&(X<W-1))
    wm=q/norm
    tar=np.mean(np.sum(hp.mean(0)[4:-4]*wm[4:-4,None,None,:],axis=-1),axis=0)[yy,xx]
    P=np.stack([np.ones(len(yy)),(yy-cy)/8,(xx-cx)/8],axis=1)
    b0=tar-P@np.linalg.lstsq(P,tar,rcond=None)[0]
    def bump(v,y,x):
        return np.exp(-.5*((y-v[1])/v[3])**2-.5*((x-v[2])/v[4])**2)
    def err(v):
        return v[0]*bump(v,yy,xx)+P@v[5:]-tar
    v=least_squares(err,[max(.03,norm),cy,cx,1.5,1.5,0,0,0],
        bounds=([.005,cy-2,cx-2,.55,.55,-1,-1,-1],[1.,cy+2,cx+2,5.,5.,1,1,1]),max_nfev=60,loss='soft_l1',f_scale=.025).x
    quality=1-np.sum(err(v)**2)/max(np.sum(b0*b0),1e-8)
    if quality<.45:return None,{'status':'BAD_SHAPE','quality':float(quality)}
    g=bump(v,Y,X);roi=(g>.025)&(Y>0)&(Y<H-1)&(X>0)&(X<W-1)&(p==5).any(0);y,x=np.nonzero(roi);G=g[y,x]
    if len(y)<8:return None,{'status':'SMALL'}
    sc=np.maximum(np.sqrt(np.mean((c-r)**2,axis=(1,2,3))),.02)[:,None,None]
    base=r[:,:,y,x]
    res=((c[:,:,y,x]-base)/sc).transpose(1,0,2).astype('d')
    rx={i:((r[:,:,y,x+i]-base)*G/sc).transpose(1,0,2) for i in (-1,1)}
    ry={j:((r[:,:,y+j,x]-base)*G/sc).transpose(1,0,2) for j in (-1,1)}
    xy={(i,j):((r[:,:,y+j,x+i]-r[:,:,y+j,x]-r[:,:,y,x+i]+base)*G**2/sc).transpose(1,0,2) for i in (-1,1) for j in (-1,1)}
    N=np.stack([(a[:,:,y,x]/sc).transpose(1,0,2) for a in nuisance(history,r)],-1)
    def prepare(k):
        ch=slice(k,None,2);NN=N[:,ch].reshape(T,-1,N.shape[-1]);P=projector(NN,.12)
        def C(a):return P(a[:,ch].reshape(T,-1))
        return C(res),{(i,j):(C(rx[i]),C(ry[j]),C(xy[(i,j)])) for i in (-1,1) for j in (-1,1)}
    def solve(data):
        rr,terms=data;best=np.full(T,np.inf);out=np.zeros((T,2))
        for (i,j),(A,B,C) in terms.items():
            u=np.zeros(T);v=np.zeros(T)
            for _ in range(8):
                uu=u[:,None];vv=v[:,None];e=rr-A*uu-B*vv-C*uu*vv
                a=A+C*vv;b=B+C*uu
                aa=np.sum(a*a,axis=-1)+1e-8;bb=np.sum(b*b,axis=-1)+1e-8;ab=np.sum(a*b,axis=-1);az=np.sum(a*e,axis=-1);bz=np.sum(b*e,axis=-1)
                det=np.maximum(aa*bb-ab*ab,1e-10)
                u=np.clip(u+.85*(bb*az-ab*bz)/det,0,.48);v=np.clip(v+.85*(aa*bz-ab*az)/det,0,.48)
            e=rr-A*u[:,None]-B*v[:,None]-C*u[:,None]*v[:,None]
            loss=np.sum(e*e,axis=1);take=loss<best;out[take,0]=i*u[take];out[take,1]=j*v[take];best[take]=loss[take]
        out[:3]=0;out[-2:]=0;return out
    def loss(data,q):
        rr,terms=data;e=np.zeros_like(rr)
        for (i,j),(A,B,C) in terms.items():
            m=((q[:,0]>=0)==(i==1))&((q[:,1]>=0)==(j==1));u=np.abs(q[m,0,None]);v=np.abs(q[m,1,None])
            e[m]=rr[m]-A[m]*u-B[m]*v-C[m]*u*v
        return float(np.sum(e[3:-2]**2))
    data=[prepare(i) for i in (0,1)]
    a,b=map(solve,data);q=(a+b)*.5
    def cos(a,b):return float(np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-8))
    agreement=cos(a[4:-4],b[4:-4])
    gains=[1-loss(data[k],z)/max(loss(data[k],np.zeros_like(z)),1e-8) for k,z in [(0,b),(1,a)]]
    ser=q[4:-4]-q[4:-4].mean(0);e=np.sum(ser*ser,axis=1);spread=float(np.sum(e)**2/max(np.sum(e*e)*len(e),1e-8))
    P=np.sum(abs(np.fft.rfft(ser*np.hanning(len(ser))[:,None],axis=0))**2,axis=1);freq=np.fft.rfftfreq(len(ser));hf=float(np.sum(P[freq>=.18])/max(np.sum(P[freq>=.045]),1e-8))
    _,sv,vt=np.linalg.svd(ser,full_matrices=False);rank=float(sv[0]**2/max(np.sum(sv*sv),1e-8));d=np.diff(ser@vt[0]);strength=float(np.sqrt(np.mean((ser@vt[0])**2)))
    rev=float(np.sum((np.abs(d[:-1])>.35*strength)&(np.abs(d[1:])>.35*strength)&(d[:-1]*d[1:]<0))/max(len(d)-1,1))
    info=dict(agreement=agreement,gains=gains,spread=spread,hf=hf,reversals=rev,rank=rank,quality=float(quality),strength=strength,shape=v[:5].tolist())
    if agreement<.90 or min(gains)<.10 or spread<.30 or not(hf>=.58 or (hf>=.40 and rev>=.35)) or strength<.03:return None,{'status':'REJECT',**info}
    # Rank-one is picked only if independent heldout fit supports it.
    if rank>.95:
        z=(q@vt[0])[:,None]*vt[0][None]
        if all(loss(d,z)<=loss(d,q)*1.01 for d in data):q=z
    # No temporal smoothing; q is geometric displacement, inverse only once.
    f=q[:,None,None,:]*g[None,:,:,None]
    m=(g[None]>.025)&(np.linalg.norm(f,axis=-1)>.006)&(p==5);m[:3]=False;m[-2:]=False
    f=np.where(m[...,None],f,0).astype('f')
    return {'field':f,'peak':[cy,cx],'source':'R41','strength':float(s0*agreement*np.sqrt(quality)),'info':{'status':'R41','period':0,**info}}, {'status':'ACCEPT',**info}

def scan(history,c):
    out=[];log=[]
    for y,x,s,mag,co in candidates(history,c):
        if any((y-a['peak'][0])**2+(x-a['peak'][1])**2<36 for a in out):continue
        f,info=fit_candidate(history,c,y,x,s)
        log.append({'peak':[y,x],'detection':{'score':s,'mag':mag,'co':co},**info})
        if f is not None:out.append(f)
    return out,log
