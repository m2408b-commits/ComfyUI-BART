"""Experimental moving support R42. Fit trajectory, not image smoothing.
Predict displacement on independent channel partitions, compare against
stationary hypothesis with a common projected forward objective."""
import numpy as np
from scipy.optimize import least_squares
from ..r32_trial.cross_reference import predict
from .common import local_priority
from .projected_scan import projector,nuisance

def refine(history,c,candidate,window_seed=False):
    f0=candidate['field'];T,H,W=f0.shape[:3];Y,X=np.mgrid[:H,:W];cy,cx=candidate['peak']
    p=local_priority((T,H,W),cy,cx,10);r=predict(history,c,p)
    if r is None:return candidate,{'status':'BAD_REF'}
    # Start with a data-derived footprint. A moving footprint broadens the
    # aggregate fit; independent per-time fits infer actual trajectory.
    e=np.linalg.norm(f0,axis=-1).sum(0);den=max(e.sum(),1e-8)
    sy=np.clip(np.sqrt(np.sum((Y-np.sum(Y*e)/den)**2*e)/den),.85,3.0)
    sx=np.clip(np.sqrt(np.sum((X-np.sum(X*e)/den)**2*e)/den),.85,3.0)
    yy,xx=np.nonzero(((Y-cy)**2+(X-cx)**2<100)&(Y>0)&(Y<H-1)&(X>0)&(X<W-1))
    sc=np.maximum(np.sqrt(np.mean((c-r)**2,axis=(1,2,3))),.02)[:,None,None]
    base=r[:,:,yy,xx]
    R=((c[:,:,yy,xx]-base)/sc).transpose(1,0,2).astype('f')
    rx={i:((r[:,:,yy,xx+i]-base)/sc).transpose(1,0,2) for i in (-1,1)}
    ry={j:((r[:,:,yy+j,xx]-base)/sc).transpose(1,0,2) for j in (-1,1)}
    xy={(i,j):((r[:,:,yy+j,xx+i]-r[:,:,yy+j,xx]-r[:,:,yy,xx+i]+base)/sc).transpose(1,0,2) for i in (-1,1) for j in (-1,1)}
    N=np.stack([(a[:,:,yy,xx]/sc).transpose(1,0,2) for a in nuisance(history,r)],-1)
    cells=[]
    for k in (0,1):
        cs=slice(k,None,2);P=projector(N[:,cs].reshape(T,-1,N.shape[-1]),.12)
        # spatial weighting depends on fitted Gaussian, so projection occurs
        # on the modeled forward residual, not beforehand on derivative arrays.
        cells.append((cs,P))
    def model(t,z):
        u,v,y,x,wy,wx=z;g=np.exp(-.5*((yy-y)/wy)**2-.5*((xx-x)/wx)**2)
        ax=np.abs(u)*g;ay=np.abs(v)*g;i=1 if u>=0 else -1;j=1 if v>=0 else -1
        return ax*rx[i][t]+ay*ry[j][t]+ax*ay*xy[i,j][t]
    tt=np.linspace(-1,1,T);path=[];q0=[];ws=[]
    for t in range(T):
        a=np.linalg.norm(f0[t],axis=-1);pos=np.unravel_index(a.argmax(),a.shape) if a.max()>0 else (cy,cx)
        q0.append(f0[t,pos[0],pos[1]]);ws.append([sy,sx])
    q0=np.array(q0,float);ws=np.array(ws)
    # Per-token independent projectors for use inside optimizer.
    PP=[]
    for k in (0,1):
        cs=slice(k,None,2)
        PP.append([projector(N[t,cs].reshape(-1,N.shape[-1]),.12) for t in range(T)])
    lo=np.array([-.48,-.48,max(1,cy-4.5),max(1,cx-4.5),.65,.65])
    hi=np.array([.48,.48,min(H-2,cy+4.5),min(W-2,cx+4.5),3.7,3.7])
    def fit_single(k):
        cs=slice(k,None,2);z0=np.tile([0.,0.,cy,cx,sy,sx],(T,1));z0[:,:2]=q0
        out=z0.copy()
        # Coarse spatial matched filter provides a nonzero starting displacement
        # and a position even when the previous stationary fit is almost zero.
        centers=np.array([(y,x) for y in np.arange(np.ceil(lo[2]),np.floor(hi[2])+1) for x in np.arange(np.ceil(lo[3]),np.floor(hi[3])+1)])
        GG=np.exp(-.5*((yy[:,None]-centers[None,:,0])/sy)**2-.5*((xx[:,None]-centers[None,:,1])/sx)**2)
        for t in range(3,T-2):
            def fun(z):return PP[k][t]((R[t,cs]-model(t,z)[cs]).ravel())
            nn=N[t,cs].reshape(-1,N.shape[-1]);nn=nn/np.maximum(np.linalg.norm(nn,axis=0),1e-8)
            M=np.linalg.inv(nn.T@nn+.12*np.eye(nn.shape[-1]))
            def P(z):return z-nn@(M@(nn.T@z))
            rr=P(R[t,cs].ravel())
            xxg=(((rx[1][t,cs]-rx[-1][t,cs])*.5)[:,:,None]*GG[None]).reshape(len(rr),-1)
            yyg=(((ry[1][t,cs]-ry[-1][t,cs])*.5)[:,:,None]*GG[None]).reshape(len(rr),-1)
            xg=P(xxg);yg=P(yyg)
            xx0=np.sum(xg*xg,axis=0)+1e-8;yy0=np.sum(yg*yg,axis=0)+1e-8;xy0=np.sum(xg*yg,axis=0)
            xr=rr@xg;yr=rr@yg;det=np.maximum(xx0*yy0-xy0*xy0,1e-9)
            u=np.clip((yy0*xr-xy0*yr)/det,-.45,.45);v=np.clip((xx0*yr-xy0*xr)/det,-.45,.45)
            loss=(rr@rr)-2*(xr*u+yr*v)+xx0*u*u+yy0*v*v+2*xy0*u*v
            k0=int(np.argmin(loss))
            z=np.clip(np.r_[u[k0],v[k0],centers[k0],sy,sx],lo+1e-5,hi-1e-5)
            out[t]=least_squares(fun,z,bounds=(lo,hi),max_nfev=30,ftol=.001,diff_step=.005).x
        amp=np.linalg.norm(out[:,:2],axis=1);use=np.arange(3,T-2);weight=np.maximum(amp[use],.01)**1.5
        # Low-dimensional path basis: no conditioning on known corruption.
        # Fit a polynomial trajectory and common robust width.
        # Weighted curvature penalty on estimated path only. This does not
        # filter the actual latent or its displacement waveform.
        weight=np.zeros(T)
        quality=np.zeros(T)
        for t in use:
            rr=PP[k][t](R[t,cs].ravel());ee=PP[k][t]((R[t,cs]-model(t,out[t])[cs]).ravel())
            quality[t]=np.clip(1.-np.sum(ee*ee)/max(np.sum(rr*rr),1e-8),0.,1.)
        weight[use]=(amp[use]/max(np.median(amp[use]),.025))**2*quality[use]**2
        weight=np.clip(weight,0,9)
        # Multiple low-dimensional smooth path hypotheses, chosen by temporal
        # cross-validation of the measured positions, not injected path.
        bases=[np.stack([tt**i for i in range(d+1)],1) for d in (1,2,3)]
        bases += [np.stack([np.ones(T),tt,np.sin(np.pi*f*tt),np.cos(np.pi*f*tt)],1) for f in (.5,.75,1.,1.25,1.5)]
        def fit(B,y,mask):
            ww=weight*mask
            for _ in range(5):
                Q=B.T@(B*ww[:,None])+1e-6*np.eye(B.shape[1])
                z=np.linalg.solve(Q,B.T@(y*ww));e=y-B@z
                scale=max(.12,1.4826*np.median(np.abs(e[mask])))
                ww=weight*mask*np.minimum(1,1.5*scale/np.maximum(np.abs(e),1e-8))
            return B@z
        paths=[]
        for axis in (2,3):
            y=out[:,axis];options=[]
            for B in bases:
                sums=den=0.
                for phase in range(3):
                    valid=(np.arange(T)%3==phase)&(weight>0)
                    train=(~valid)&(weight>0)
                    if train.sum()<8:continue
                    pr=fit(B,y,train);err=np.minimum((y-pr)**2,4.0)
                    sums+=np.sum(err[valid]*weight[valid]);den+=np.sum(weight[valid])
                options.append((sums/max(den,1e-8)+.004*B.shape[1],B))
            B=min(options,key=lambda a:a[0])[1]
            paths.append(fit(B,y,weight>0))
        traj=np.stack(paths,1)
        traj=np.clip(traj,lo[2:4],hi[2:4])
        # Only strong displacement cells identify width reliably.
        good=use[amp[use]>=max(.035,np.median(amp[use]))];Wv=np.median(out[good,4:],axis=0) if len(good)>=6 else np.median(out[use,4:],axis=0)
        q=np.zeros((T,2))
        for t in use:
            def fun(z):
                arg=np.r_[z,traj[t],Wv];return PP[k][t]((R[t,cs]-model(t,arg)[cs]).ravel())
            q[t]=least_squares(fun,np.clip(out[t,:2],-.479,.479),bounds=(-.48,.48),max_nfev=17,diff_step=.005).x
        return traj,Wv,q
    pa,wa,qa=fit_single(0);pb,wb,qb=fit_single(1);ids=slice(4,T-4)
    qco=float(np.sum(qa[ids]*qb[ids])/max(np.linalg.norm(qa[ids])*np.linalg.norm(qb[ids]),1e-8));patherr=float(np.sqrt(np.mean((pa[ids]-pb[ids])**2)))
    extent=float(np.max(np.ptp((pa[ids]+pb[ids])*.5,axis=0)))
    widtherr=float(np.linalg.norm(wa-wb))
    info={'q_agreement':qco,'path_error':patherr,'extent':extent,'width_error':widtherr,'widths':[wa.tolist(),wb.tolist()]}
    if qco<.92 or patherr>.75 or extent<1.6 or widtherr>.45:return candidate,{'status':'TRACK_REJECT',**info}
    def baseline(t):
        u=f0[t,yy,xx,0];v=f0[t,yy,xx,1];px=np.maximum(u,0);nx=np.maximum(-u,0);py=np.maximum(v,0);ny=np.maximum(-v,0)
        return px*rx[1][t]+nx*rx[-1][t]+py*ry[1][t]+ny*ry[-1][t]+px*py*xy[1,1][t]+nx*py*xy[-1,1][t]+px*ny*xy[1,-1][t]+nx*ny*xy[-1,-1][t]
    ratios=[];null_ratios=[]
    for path,width,q,k in [(pa,wa,qa,1),(pb,wb,qb,0)]:
        cs=slice(k,None,2);a=bb=null=0.
        for t in range(3,T-2):
            null+=float(np.sum(PP[k][t](R[t,cs].ravel())**2))
            a+=float(np.sum(PP[k][t]((R[t,cs]-baseline(t)[cs]).ravel())**2))
            bb+=float(np.sum(PP[k][t]((R[t,cs]-model(t,np.r_[q[t],path[t],width])[cs]).ravel())**2))
        ratios.append(bb/max(a,1e-8));null_ratios.append(bb/max(null,1e-8))
    if max(ratios)>=(.97 if window_seed else .93) or (window_seed and max(null_ratios)>=.75):return candidate,{'status':'HOLDOUT_REJECT','ratios':ratios,'null_ratios':null_ratios,**info}
    path=(pa+pb)*.5;w=(wa+wb)*.5;q=(qa+qb)*.5
    new=np.zeros_like(f0)
    for t in range(3,T-2):
        y,x=path[t];g=np.exp(-.5*((Y-y)/w[0])**2-.5*((X-x)/w[1])**2)
        m=(g>.025)&(np.hypot(*q[t])*g>.006)&(p[t]==5)&(Y>0)&(Y<H-1)&(X>0)&(X<W-1)
        new[t]=np.where(m[...,None],q[t]*g[...,None],0)
    return {**candidate,'field':new,'source':'R42_TRACK'}, {'status':'TRACK','ratios':ratios,'null_ratios':null_ratios,**info,'start':path[3].tolist(),'end':path[-3].tolist()}
