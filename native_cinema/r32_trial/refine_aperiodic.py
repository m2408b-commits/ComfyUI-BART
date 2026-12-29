"""Refine a confirmed nonperiodic warp using shared displacement axis,
forward bilinear residual and jointly fitted spatial extent. No injected
field is supplied. The detector and regulator remain in control."""
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
def refine(ref,c,p,mean,priority,history=None, debug=False):
    T,H,W=c.shape[1:]; Y,X=np.mgrid[:H,:W]
    # The scanner has already accepted the region and motion evidence.
    _,cy,cx,sy,sx,*_=p
    yy,xx=np.nonzero(((Y-cy)**2+(X-cx)**2<=81)&(Y>0)&(Y<H-1)&(X>0)&(X<W-1)&(priority==5).any(0))
    if len(yy)<10:return None
    scale=np.maximum(np.sqrt(np.mean((ref-c)**2,axis=(1,2,3))),.02)[:,None,None]
    r=ref[:,:,yy,xx]/scale
    obs=c[:,:,yy,xx]/scale
    residual=(obs-r).transpose(1,0,2).astype('d')
    rx={s:(ref[:,:,yy,xx+s]/scale-r).transpose(1,0,2).astype('d') for s in (-1,1)}
    ry={s:(ref[:,:,yy+s,xx]/scale-r).transpose(1,0,2).astype('d') for s in (-1,1)}
    rxy={(sx,sy):(ref[:,:,yy+sy,xx+sx]/scale-ref[:,:,yy,xx+sx]/scale-ref[:,:,yy+sy,xx]/scale+r).transpose(1,0,2).astype('d') for sy in (-1,1) for sx in (-1,1)}
    _,ss,vt=np.linalg.svd(mean[4:-4]-np.mean(mean[4:-4],0),full_matrices=False)
    if ss[0]**2/max(np.sum(ss*ss),1e-8)<.90:return None
    theta0=np.arctan2(vt[0,1],vt[0,0]);use=slice(3,T-2)
    def field(co,sl=slice(None)):
        y0,x0,ly,lx,angle=co
        bump=np.exp(-.5*((yy-y0)/np.exp(ly))**2-.5*((xx-x0)/np.exp(lx))**2)
        ux=np.cos(angle);vy=np.sin(angle)
        targ=residual[sl]
        norm=(targ*targ).sum((1,2))
        seqs=[];losses=[]
        for sign in (-1,1):
            u,v=ux*sign,vy*sign
            xs=1 if u>=0 else -1;ys=1 if v>=0 else -1
            A=(abs(u)*rx[xs][sl]+abs(v)*ry[ys][sl])*bump[None,None]
            B=abs(u*v)*rxy[(xs,ys)][sl]*bump[None,None]**2
            # 1-D exact forward displacement: residual = A*s + B*s².
            d0=np.sum(targ*A,axis=(1,2));d1=np.sum(targ*B,axis=(1,2));aa=np.sum(A*A,axis=(1,2));ab=np.sum(A*B,axis=(1,2));bb=np.sum(B*B,axis=(1,2))
            s=np.clip(d0/np.maximum(aa,1e-10),0,.65)
            for _ in range(5):
                grad=-d0+(aa-2*d1)*s+3*ab*s*s+2*bb*s*s*s
                hess=aa-2*d1+6*ab*s+6*bb*s*s
                s=np.clip(s-grad/np.maximum(hess,.15*aa+1e-10),0,.65)
            loss=norm-2*d0*s+(aa-2*d1)*s*s+2*ab*s**3+bb*s**4
            seqs.append(s*sign);losses.append(loss)
        z=losses[1]<losses[0]
        return np.where(z,seqs[1],seqs[0]),np.where(z,losses[1],losses[0])
    init=[cy,cx,np.log(sy),np.log(sx),theta0]
    bounds=[(cy-1.2,cy+1.2),(cx-1.2,cx+1.2),(np.log(.65),np.log(5.5)),(np.log(.65),np.log(5.5)),(theta0-.35,theta0+.35)]
    init=np.clip(init,[a for a,b in bounds],[b for a,b in bounds])
    def obj(co):
        s,l=field(co,use)
        return l.sum()/max(np.sum(residual[use]**2),1e-10)
    ans=minimize(obj,init,method='L-BFGS-B',bounds=bounds,options={'maxiter':18,'ftol':1e-6,'eps':.002})
    co=ans.x
    s,_=field(co,use)
    # Reference misregistration can introduce slow bias. Use a robust local
    # low-pass estimate, deliberately preserve fast displacement.
    full=np.zeros(T);full[use]=s
    # Calibration from the untouched first/last times is not assumed.
    bias=gaussian_filter(full,5.,mode='nearest')
    full-=.25*bias
    full[:3]=0;full[-2:]=0
    bump=np.exp(-.5*((Y-co[0])/np.exp(co[2]))**2-.5*((X-co[1])/np.exp(co[3]))**2)
    refined=full[:,None]*np.array([np.cos(co[4]),np.sin(co[4])])[None]
    detail=dict(refined_loss=float(ans.fun),shape=co.tolist(),before=float(obj(init)))
    if debug and history is not None:
        direction=np.cos(co[4]),np.sin(co[4])
        pred=np.gradient(ref,axis=3)*direction[0]+np.gradient(ref,axis=2)*direction[1]
        grad=pred*bump[None,None]
        # Prior update projection, using only historical clean predictions.
        projects=[]
        for aa,bb in [(history[-1],history[-2]),(history[-2],history[-3]),(ref,history[-1])]:
            r=aa-bb
            z=(r*grad).sum((0,2,3))/np.maximum((grad*grad).sum((0,2,3)),1e-10)
            projects.append(z)
        detail['wave']=full.tolist()
        detail['projects']=[x.tolist() for x in projects]
    return refined.astype('f'),bump.astype('f'),detail
